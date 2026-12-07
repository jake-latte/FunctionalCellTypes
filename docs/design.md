# `fct` library design — the contract between modules

This document fixes the interfaces that the work items implement, so that
pieces built in parallel fit together. It is the *present* design; it is not a
changelog. Everything in `playground.ipynb` is the numerical reference: ports
must reproduce its maths exactly (same formulas, same defaults), only the
*packaging* changes.

## What goes to GitHub

- Tracked: code, docs (issues, results notes, design, status), presets, the uv files (`pyproject.toml`,
  `uv.lock`, `.python-version`) and the output-free notebooks.
- Local only: experiment results and caches, checkpoints, executed notebooks (executed copies go
  in `tmp/`, which is ignored; `tests/test_notebooks_output_free.py` fails on a tracked notebook with outputs).
- An experiment ROOT (a directory holding an exp.json) outside any `tmp/` directory is tracked by its
  exp.json alone: `fct exp init` (`exp.init_root`) writes `ROOT/.gitignore` (`fct/spec_ignore.py`)
  ignoring everything except `.gitignore` and `exp.json`. A ROOT under `tmp/` gets no file. An
  existing `.gitignore` that differs is refused, never overwritten. `scripts/track_exp_specs.py REPO
  [--dry-run | --write]` adds the file to the ROOTs that predate this rule; it never runs git.
- The `*` ignore does not untrack files git already tracks: for a ROOT with tracked results run
  `git rm -r --cached -- .` there, then `git add exp.json .gitignore` (the script warns when it sees tracked results).
- A fork regenerates the results with `fct exp run ROOT`: `exp init` writes only exp.json (and the `.gitignore`), so
  a cloned exp.json alone supports `exp status`, `exp list` and `exp run` (tested in `tests/test_spec_ignore.py`).

## Package layout

```
fct/
  __init__.py
  schema.py        # StrictModel, the constrained field types and LatentBound shared by every config model, and per_latent_bounds (here, not in config or tasks, to avoid their import cycle)
  config.py        # pydantic Config (data/net/train/meanfield/analysis/spatial/device), JSON I/O, section hashes
  activations.py   # PHI registry (name -> callable), get_phi, phi_prime
  cache.py         # cache-directory layout + load_or_compute helpers (I/O layer)
  data.py          # task / data generation (Dataset, fourier_embedding, embed, grid_targets, task_dims)
  tasks.py         # pure generators of the linear-teacher, object-action and what-where tasks
  model.py         # MLP architecture, make_net
  train.py         # training loop with checkpoint / resume (Adam or SGLD), full batch or online
  online.py        # online learning (train.batch_size): each member's seeded stream of fresh batches (DataStreams, data_stream_seed)
  sgld.py          # SGLD torch optimiser; MemberNoise, one noise generator per ensemble member
  samples.py       # the store of posterior samples along SGLD chains (train/samples/): schedule, write, resume check, extension merge, disk budget, lazy SampleSet (I/O layer)
  hmc.py           # SingleSiteHMC sampler, the pure single-site density pieces, linear-algebra helpers
  importance.py    # ImportanceSampler: self-normalised IS of the single-site density from the prior
  meanfield.py     # saddle-point solver: the exact linear solve (public), the sampled Algorithm 1 with checkpoint / resume (private)
  linear_meanfield.py  # the exact linear saddle point: damped fixed-point iteration, Anderson-accelerated, pure computation
  ansatz_meanfield.py  # the ansatz-restricted linear saddle point: kernels diagonal in a fixed basis (XX^T's or YY^T's eigenbasis), per-mode equations, distance from the general solve (pure)
  analyse.py       # pure analysis functions + cached wrappers
  modularity.py    # neuron-factor mutual information, preference, MIR (pure)
  tuning.py        # tuning_curves (MIR's bins) and select_neurons: pure helpers for the phase-transition notebook
  exp_report.py   # MirRecord and mir_matrix: experiment records -> (layer, lambda_r, lambda_w) MIR array
  exp_view.py     # experiment ROOT -> the figures of a lambda_exp experiment (the phase-transition notebook): setting snapping, MIR records of one depth/activation, tuning of one layer
  monitor.py       # make_monitor picks the training hook by train.monitor_kind: make_mir_monitor (per-layer MIR) or make_spectrum_monitor (per-layer spectra, hexatic moment, theta histogram)
  toy_analysis.py  # the toy model's predictions (latex/article/appendix/toy.tex) on a trained L = 1 net of task 'toy': gram matrix in the sector basis and its off-block mass, cross-sector mixing, sector weights against q_a = 1/sqrt(lambda_a + a_a^2), non-negative rates, seed frame angles and loading similarity, and its rotation null (rotation_null_similarity: sim(W_a, W_b) against sim(W_a, R W_b), R Haar within each sector); members' mean and SE (pure, plus the reader load_toy_run); an online run is predicted from the task's law (population_law: a_a the radius, lambda_a = a_a^2/(d_a+2)), the evaluation sample's prediction reported beside it
  toy_stats.py     # the toy notebook's pure analyses: a neuron's rate on one sector's disk (slice_rates, sector_plane, plane_fraction), aligned_profile and population_map (both free of the neurons' order), representative_neurons and neuron_order, sector_allocation (argmax, nearly pure and participation ratio), ensemble_tuning, data_covariance in the sector basis, gram_mean_sem, chain_measures and half_drift, chain_mir (the MIR monitor's estimator on chain samples), chain_seed_measures, seed_summary (rotation null, self-rotation and its Gram-matched, weights-only and gauge references), temperature_windows (T_eff beta), drift_threshold, rate_nonlinearity, output_agreement against M, overview_values and setting_overview
  toy_view.py      # a toy experiment ROOT read for the toy notebook (read-only): the facet selector over the linked spectrum and activation axes (choose_toy_setting, short names iso / two-lambda / two-d and id / relu / tanh), load_toy_setting (final.pt, or the latest checkpoint of a partial run, with the chain samples so far), load_overview
  toy_draw.py      # the toy notebook's figures (plot_* take an ax, fig_* assemble), in fct.draw's style
  toy_report.py    # the toy notebook's sections: text computed from the numbers + figures, one *_items function per section
  spatial.py       # torus embeddings, wrapped Gaussian weight kernels K = K_post (x) K_pre, penalty matrices M = K^{-1}, the factorised weight quadratic form (pure)
  spectrum.py      # tuning maps on the ring, unitary-DFT spectra per latent mode and the null mean, q_1/2 / share / lag-1, cos 4 theta, the hexatic moment, theta histograms, record and member errors (pure)
  spatial_exp.py  # spatial-experiment notebook: pick one setting of a spatial experiment by axis values, load its trained net and the 3^k latent-lattice test set
  spatial_view.py  # spatial-prior notebook: config, resumable run, ring/lattice layout of neurons and weights, empirical kernels (pure + one I/O function)
  linear_theory.py # the linear one-hidden-layer theory on a ring from a Config and a Dataset: per-mode spectra for an orthonormal teacher, their summaries, the ansatz-free kernel for any teacher (pure)
  linear_ring.py   # the linear-ring experiments: a setting's predicted law, ring-averaged statistics of the member-averaged final-state spectrum with bootstrap SEs, the comparison rules, the relaxation diagnostic, the notebook's measurements (pure, except predicted_law)
  large_data.py    # large-data SGLD analysis: invariant observables of a sample (batched over members), Phi, its statistics against N (log-log slopes of the positive ones, SEs over chains, Student-t slope intervals), data spectra with the [XX^T, YY^T] commutator in low rank (pure)
  large_data_view.py # a large_data experiment ROOT read into the notebook's arrays (no plotting; float64): `large_data_settings` (sizes, realised nu = P/N and alpha = P/D, status), `setting_data`, `loss_curves`, `sample_observables` (every observable of every sample but f_test, (B, S, ...), plus the chains' initial states; lazy, cached in SETTING/analysis/ under a key of train hash, `ObservableSpec`, schedule, held-out seed, dtype and observable definition, refused by field name on a mismatch), `setting_phi_summaries` / `phi_by_setting` / `phi_scaling` (Phi summaries from the features, own cache, SEs over chains), `mixing_summary` (one `MixingRow` per scalar observable; undefined measures record why, ShortChainWarnings are recorded), `energy_pvalues` (pairwise, thinned by 2 tau_int, undefined when fewer than 6 points per chain remain); every reader refuses a setting that is not done (`UnfinishedSettingError`)
  linear_variants_view.py  # a linear-variants ROOT (one regime, three tasks) read into the notebook's numbers: each sample reduced to its features and outputs on the data frame (cached in SETTING/analysis/linear_variants.pt), errors and the solved verdict, tuning against the prior, kernels and pooled spans, the exact and ansatz mean field against the samples (no plotting; float64)
  linear_variants_plots.py # the figures and markdown tables of the linear-variants notebook (draws what linear_variants_view returns)
  mixing.py        # MCMC mixing diagnostics on arrays of B chains x S samples: tau_int and ESS as in Stan (per chain, dense records, multi-chain), rank-normalised split-R-hat, energy permutation test, cross-chain and initial-state correlation (pure)
  ring_view.py     # linear-ring notebook: load settings and their records (RingRun accessors), the base B of the budget, measure_run, sweeps, panel arguments, and the notebook's markdown tables
  draw.py          # plotting: plot_* take an ax, fig_* assemble figures; never plt.show()
  exp.py         # an experiment, a batch of runs over Config fields (its axes): ExpConfig, expand, run_setting, status, preset readers
  presets/       # one JSON file per preset: a complete base experiment (ExpConfig fields written out, with a description); see "Presets" under exp.py
  exp_migrate.py # `exp migrate`: convert a folder written by older code (sweep.json, grid, grid_hash) to exp.json, axes, exp_hash
  exp_migrate_lr.py # `exp migrate-lr`: convert an SGLD experiment whose lr was the step to the intensive lr (step N lr), re-stamping its runs
  explanations.py  # MIR_EXPLANATION: the notebook's markdown/LaTeX definition of raw, corrected and chance-baseline MIR
  report.py        # what the results notebook shows: read-only load of an experiment ROOT, final-MIR table, prose from numbers
  exemplar.py      # the exemplar notebook's logic: config from flat settings, cache layout, cached train / solve, live refresh
  cli.py           # argparse CLI: init / train / solve / plot / plot-example / experiment
  __main__.py      # `python -m fct ...` -> cli.main()
notebooks/         # build_modularity.py, build_phase_transition.py, build_spatial.py, build_spatial_exp.py, build_phase_transition_exp.py, build_linear_ring.py, build_exemplar.py, build_linear_variants.py, build_toy.py build + execute the notebooks (cells are one-line library calls, except build_spatial.py's figure cells, which define their own plotting functions)
tests/             # pytest, synthetic fixtures only, CPU, tiny sizes
docs/design.md     # this file
docs/issues/*.md   # current work items (finished ones move to docs/issues/archive/)
pyproject.toml, uv.lock, .gitignore, README.md
```

Environment: `uv` + `pyproject.toml` + committed `uv.lock`. Tests run with
`uv run pytest`. Pytest config: `[tool.pytest.ini_options] testpaths=["tests"]`,
`pythonpath=["."]`. Dependencies: torch>=2.11, numpy, scikit-learn, matplotlib,
pydantic>=2; dev: pytest, ruff. `ruff` config: line length 100.

## Cache directory layout

The CLI takes one positional argument `CACHE_DIR`. Everything lives under it:

```
CACHE_DIR/config.json                # written by `init`; the single source of hyperparameters
CACHE_DIR/data/dataset.pt            # generated task data
CACHE_DIR/train/ckpt_<epoch:06d>.pt  # periodic checkpoint (only the latest kept)
CACHE_DIR/train/final.pt             # final trained model (+ history)
CACHE_DIR/train/samples/sample_<epoch:06d>.pt  # posterior sample of every member at that epoch (float32, leading member axis); only when train.sample_int > 0
CACHE_DIR/train/extend_<b0>-<B>/     # members b0 .. B-1 of an ensemble being extended (own ckpt_*.pt, final.pt and samples/); deleted once appended
CACHE_DIR/meanfield/ckpt_<outer:05d>.pt, CACHE_DIR/meanfield/final.pt
CACHE_DIR/analysis/<name>.pt         # intermediate analysis results
CACHE_DIR/figures/<name>.png
```

**Cache-or-compute everywhere.** Every `get_*` / `run_*` function first looks
for an existing artefact under `CACHE_DIR` and only computes on a miss. Train
and solve resume from the latest checkpoint; if `final.pt` exists they return it
without recomputing. Caches are disposable: deleting a subdirectory only costs
time (principle 3). `CACHE_DIR` is git-ignored.

**Staleness is an error, not a silent recompute.** Each artefact stores the
hash of the config sections it depends on (`Config.section_hash(...)`). On load,
a mismatch raises `StaleCacheError` naming the file and telling the user to use
a fresh cache directory or delete the stale artefact (principle 9).

| artefact   | depends on sections                        |
|------------|--------------------------------------------|
| data       | data                                       |
| train      | data, net, train                           |
| meanfield  | data, net, train, meanfield (problem + hashed solver fields) |
| analysis   | data, net, train, analysis                 |

Every artefact additionally depends on `dtype`; `section_hash` always includes it. The hash of any set of sections that
includes `train` also folds in `config.LOSS_VERSION`, the version of the loss definition in `compute_loss`. It is code,
not a config field, and must be increased whenever the loss changes meaning. Version 3 sums the rate penalty over the
samples (version 1 summed it, version 2 averaged it): every train cache (`train/ckpt_*.pt`, `train/final.pt`) and meanfield cache made before that
change is rejected with `StaleCacheError` the next time it is loaded; data caches are unaffected. An experiment ROOT whose
settings were finished before the change is not silently reused: `exp status` lists them as `stale`, `run_setting` raises
`StaleCacheError` instead of calling them done, and the results notebook shows them with a note and no results. Use fresh cache directories or
delete the old ones. Likewise the hash of any set of sections that includes `net` folds in `config.MODEL_VERSION`, the
version of the forward pass of `MLP`. Version 2 reads the output from the post-activations, `Z = V^T phi(h^L) / N`
(version 1 read it from the pre-activation `h^L`): every train and meanfield cache made under version 1 is rejected with
`StaleCacheError`, and an experiment ROOT of version-1 runs shows them as `stale`. `train.optimizer` and `train.beta` (SGLD, below) are hashed only when `optimizer == "sgld"`: for Adam both are dropped from the
hashed train section, so every pre-existing Adam hash and cache is unchanged. Likewise `train.monitor_bins` and `train.monitor_shuffles` configure only the MIR monitor and are dropped from the hash when `monitor_kind == "spectrum"`. The hash of any set of sections that includes `train` folds in `config.LOSS_VERSION`; version 4 scales the weight prior by `1 / (2 beta)` (see "Prior scaling convention" below), so every cache made under version 3 is rejected with `StaleCacheError`. Version 5 scales the rate penalty by `1 / (2 beta)` as well, which changes no number of a run with `rate_lambda = 0`, so the version folded in is `config.hashed_loss_version(train)`: `LOSS_VERSION` when `rate_lambda > 0` and `config.RATE_FREE_LOSS_VERSION` (4, the last version that changed a rate-free loss) when it is 0. Every `rate_lambda = 0` hash and cache is unchanged by version 5; a `rate_lambda > 0` one made under version 4 is rejected with `StaleCacheError` and listed `stale` by `exp status`. A later loss change that reaches rate-free configs must raise both constants. Changing a config value such as the `weight_lambda` default (now 2e-4) needs no version bump: it
enters the hash by value. The hash of an SGLD config's train section also folds in `config.SGLD_STEP_VERSION` (key
`sgld_step_version`), the meaning of `train.lr`: version 1 stepped by `lr` and is hashed as the absence of the key, version 2
steps by `N * lr` (see "SGLD" below). Every SGLD cache made under version 1 is rejected with `StaleCacheError` (its lr meant
another step); Adam hashes never carry the key, so every Adam hash and cache is unchanged. `section_hash(...,
sgld_step_version=1)` gives the version-1 hash, which only the lr migration (`exp migrate-lr`, below) uses.
A config with biases (`net.bias = true`) also folds in `config.BIAS_VERSION` (key `bias_version`) whenever `net` or
`train` is among the sections, and hashes `train.bias_var` at any value; a bias-free config carries neither, so every
bias-free hash is unchanged. Version 1 added the output bias c unscaled and put no prior on the biases (hashed as the
absence of the key); version 2 adds `c / sqrt(N)` and the bias prior (see "Biases" under model.py), so every cache of a
biased run made under version 1 is rejected with `StaleCacheError`.
The hash of any set of sections that includes `meanfield` folds in `config.MEANFIELD_ACTION_VERSION` (key
`meanfield_action_version`), the version of the mean-field action (`fct.meanfield`). Version 1 had no readout determinant
term; version 2 adds `(gamma / 2) log det(alpha I + Phi_L)`, `gamma = D_out / net.N`, and solves on every training point
unless `meanfield.n_points` is set. Every solve hash moved with it, deliberately: a solve of version 1 is another saddle
point, so `exp status` lists it as `stale` and `run_meanfield` / `load_meanfield` raise `StaleCacheError`. The data, net
and train hashes do not carry the key and did not move.

Fields added after artefacts existed. A field added to a hashed section or to exp.json is left out of it while it holds
its default, the value every artefact written before the field existed implies, so those hashes and exp.json texts stay
byte-identical and an absent field means its default; at any other value it enters, and the artefact is new. The fields
are listed once, in two tables of dotted paths: `config.HASH_OMITTED_AT_DEFAULT` for `section_hash` (`net.B`,
`net.init`, `data.teacher`, `data.orthonormal_scale`, `data.center`, `spatial.lambda_max`, `spatial.parametrisation`, `train.monitor_kind`,
`train.sample_start`, `train.sample_int`, `train.member_noise`, `train.neg_lambda`, `train.batch_size`) and
`exp.EXP_JSON_OMITTED_AT_DEFAULT` for exp.json (`description`, `B`, `init`, `linear_teacher.teacher`,
`linear_teacher.orthonormal_scale`, `linear_teacher.center`, `spatial.parametrisation`, `monitor_kind`, `base_B`, `sample_start`, `sample_int`, `member_noise`, `max_sample_bytes`). A field that
guards a run without changing any of its numbers is never hashed: `config.UNHASHED_TRAIN_FIELDS`
(`train.max_sample_bytes`, so raising the budget to extend a finished run does not make it stale). Both go through one helper,
`schema.exclude_at_default(model, table) -> exclude`, which builds the nested pydantic `exclude` and skips a path whose
parent is None (an unset `spatial` section). A new field of this kind is a new table entry, nothing else.

`schema.LatentBound = float | list[float]` types `latent_min` / `latent_max`; `schema.per_latent_bounds(latent_min, latent_max, n_latents) -> (lo, hi)` (two lists of `n_latents` floats, a scalar broadcast) is the one place the bounds are validated (list length, `lo_i < hi_i`, finite width, errors naming the field and the latent) and normalised; the data and experiment validators, the generator, the lattice and the experiment's axis-repeat check all use it. A scalar bound dumps as the bare float, so scalar configs hash as they always did.

The meanfield section enters every hash as `MeanFieldConfig.hash_payload(net.phi)`, not as its nested dump. For an
exact linear solve (`net.phi = "id"` and `linear_single_site = "exact"`, `MeanFieldConfig.is_exact_linear`) it is the
problem fields and `config.EXACT_LINEAR_FIELDS` (`linear_tol`, `linear_eta`, `linear_eta_min`, `linear_max_sweeps`,
`linear_accel`, and `linear_anderson_depth` only under `linear_accel = "anderson"`, the only iteration that reads it) and
nothing about the sampler; no other payload holds those six. `linear_single_site` enters any payload only at
`"sampled"`. Otherwise (every other activation, whose caches were written by the sampled solver) it is, unchanged: the problem fields
and the solver fields that existed before the sampler choice (`config.LEGACY_SOLVER_FIELDS`, `log_int` and `save_int`
included) in one flat dict, which is how the section was hashed before it was split. The step-control fields
(`config.STEP_CONTROL_FIELDS`: `inner_step_control`, `eta_max_phihat`, `phi_step_scale`, `inner_start`) are added each
only when it differs from its value in `config.STEP_CONTROL_LEGACY` (`health`, 1, `trace`, `previous`: with
`eta_max = 1` the plain Algorithm 1): a config that sets those values explicitly keeps the hash it had before the
fields existed (`tests/fixtures/legacy_config.json` does), while one that leaves them unset gets the new defaults, a
different iteration, and a new hash, as does every config with the new default `eta_max` (0.25). `sampler` and the importance fields (`config.IMPORTANCE_FIELDS`) are added only when
`sampler="importance"`: switching sampler makes a result stale, importance settings never touch an HMC result. The
health bounds (`config.HEALTH_BOUND_FIELDS`: `max_h2_prior_ratio`) are added each only when it differs from its default
in `config.HEALTH_BOUND_DEFAULTS` (100), so the default hashes are those of a solver without the bound. No hash covers
the health checks themselves: the check of the outer-gradient run (`meanfield._outer_run`, below) and the bound can
change the result of an existing config wherever they trip (an outer run with escaped chains, divergences, resets, a
step-size collapse or an ESS drop), and a cached solve written by code without them keeps its hash. Solves they never
trip are unchanged (the pinned solves and the tanh exemplar at its defaults, checked number for number).
Moving the hashes would reject every cache, including the large majority the checks never touch, so a cached solve is
**audited** instead (`meanfield.audit_history`, run by `load_meanfield` and by `run_meanfield` on a cache hit). It
repeats on the recorded history the checks of the outer-gradient run that the history lets one repeat, per outer step
and layer: `hmc_h2_ratio` above `max_h2_prior_ratio`; under HMC a `hmc_reset`, or `hmc_div` above `max_div_frac` of
`n_chains x n_trans_outer`; under importance sampling an `hmc_ess_frac` below `min_ess_frac` (the absolute bound
`_accept_point` holds every accepted point to). **Not auditable**, because each compares with a reference the history
does not store: the step-to-step h2 growth (the inner point before), the step-size collapse (`eps_ref`, the warm-up
step size), the importance ESS drop (`ess_ref`, the ESS of the last accepted inner point, which is not the previous
outer run's: comparing with that would accuse solves the solver accepted) and the MC error growth (`mc_ref`). A cache
can pass the audit and still differ from a fresh solve through them. The audit must never accuse a solve the solver
accepted, so it checks only what is exact. The exact linear solve (a history with any `exact_*` column) records no
sampler columns and runs no sampler, so it is not audited; a history with neither kind of column raises
`MalformedHistoryError`, and `exp status` lists such a solve as `malformed`. Every sampled history has had the audited
columns since the solver was first written; a history lacking one anyway skips that check with an
`UnauditedCacheWarning` naming the column. A failing audit raises `UnhealthyCacheError` (a `StaleCacheError`) naming
steps, layers, values and bounds; `allow_unhealthy=True` returns the cache and logs the findings. `exp status --stage
solve` lists such a solve as `unhealthy` (counted apart, from one read of its final.pt), `fct solve` and `exp run`
refuse it in one line. A checkpoint missing a history column (`HISTORY_KEYS`) resumes with it completed as NaN (not
recorded) for the steps before, and `load_meanfield` returns the same completed history (`meanfield.complete_history`);
the net columns are not completed (they exist only with a net), nor are the columns the audit reads
(`AUDITED_COLUMNS`), because NaN would read as a failure of h2 and resets: such a column stays absent, so a resumed solve
the solver accepted loads with an `UnauditedCacheWarning` and no finding. The audit and the solver share their per-check
predicates (`_h2_ok`, `_div_ok`, `_reset_ok`, `_ess_floor_ok`), so bounds and NaN handling cannot differ. On a cache
hit the order is hash, provenance (`_check_provenance`), audit, completion. A `final.pt` with no history, or one of neither
kind, is a `MalformedHistoryError` on every path (`fct solve` and `fct plot` report it in one line, `exp status` as
`malformed`). Every
solver field is in exactly one of the four lists or in `config.UNHASHED_SOLVER_FIELDS` (`tilt_tripwire_resid`, `tilt_tripwire_steps`, a check on
the result that changes no number of it; a test enforces it), so a new field has to be given a hash rule explicitly. The train and analysis hashes never include the meanfield section, so solver settings never make a training
cache stale.

## Saved files

Every `.pt` file must be loadable with `torch.load(path, weights_only=True)`:
only tensors, Python scalars/str/None, lists, dicts. No pickled modules,
functions or numpy arrays (convert numpy to lists / tensors before saving).
Models are stored as `state_dict` (the parameters `U`, `J.<k>`, `V`: the weights, or `xi`
under the whitened spatial prior, whose factors are not stored) and rebuilt from the config
with `train.make_net_from_config`.

## config.py

```python
Teacher = Literal["gaussian", "orthonormal"]       # the linear teacher's map type (DataConfig, LinearTeacherParams)
def reject_latent_range(data: Any) -> None        # ValueError naming latent_min / latent_max if a raw mapping
                                                  # still carries the removed latent_range (a before-validator of both models)
class DataConfig(BaseModel):      # model_config = ConfigDict(extra="forbid") on every model
    task: Literal["position", "linear_teacher", "object_action", "what_where"] = "position"
    P: int = 4096; D_in: int = 64
    # position task
    d: int = 2; var: float = 10.0
    cov: list[list[float]] | None = None          # None -> identity
    embedding: Literal["linear", "fourier"] = "fourier"
    # linear_teacher
    n_latents: int = 3                              # k latents, independent and uniform on [latent_min, latent_max] (per latent when a bound is a list)
    latent_min: float | list[float] = -1.0; latent_max: float | list[float] = 1.0   # each a float (all latents) or n_latents floats (latent i on [latent_min[i], latent_max[i]]); finite, lo < hi with a finite difference per latent; a config with the
                                                    # removed latent_range fails naming these two
    teacher: Teacher = "gaussian"                   # Literal["gaussian", "orthonormal"]. W_X, W_Y: iid N(0, 1/k), or the
                                                    # sign-canonical Q factor of those same draws (orthonormal columns,
                                                    # feature variance ~k/m lower); hashed only when "orthonormal"
    orthonormal_scale: OrthonormalScale = "unit"    # Literal["unit", "variance_matched"]: "variance_matched" multiplies the orthonormal
                                                    # maps by sqrt(D/K), so W^T W = (D/K) I and the feature variance is the Gaussian
                                                    # teacher's; ValueError with teacher = "gaussian"; hashed only when not "unit"
    center: bool = False                            # subtract the training mean of Z exactly, to rounding in float64 (held-out points subtract the same
                                                    # training mean); hashed only when True
    # object_action
    grid_size: int = 5; max_objects: int = 3        # G x G grid, 0..A objects
    # what_where
    n_motifs: int = 8                               # m motifs out of the 511 non-empty 3x3 patterns
    seed: int = 0
class NetConfig(BaseModel):
    N: int = 100; L: int = 3; g: float = 1.0
    phi: Literal["relu", "tanh", "sigmoid", "id"] = "relu"   # "id": phi(h) = h, a linear net
    seed: int = 0
    B: int = 1                          # ensemble size (>= 1): B > 1 trains B non-interacting nets in one run (see "Ensembles" below); hashed only when != 1
    init: Literal["standard", "prior"] = "standard"   # initial law: every parameter N(0, 1), or W from the prior the loss encodes (see "Spatial weight prior in training"); hashed only as "prior"; required by the whitened parametrisation
    bias: bool = False                  # hidden biases b (L, N) and an output bias c (D_out,) (see "Biases" under model.py); hashed only when true, with BIAS_VERSION; refused by the mean-field theories, the linear theory, the Gibbs sampler and the spatial prior
class TrainConfig(BaseModel):
    n_epochs: int = 15_000; lr: float = 1e-3   # Adam's step; under SGLD intensive, the step is N * lr (config.sgld_step)
    weight_lambda: float = 2e-4; rate_lambda: float = 1e-3
    bias_var: float = 1.0               # prior variance of every bias (> 0): the loss carries 1/(2 beta bias_var) * bias_l2; hashed exactly when net.bias is true; off its default without biases it is refused
    log_int: int = 100; save_int: int = 100; seed: int = 0
    monitor_int: int = 0                # epochs between monitor calls (>= 0); 0 disables the monitor
    monitor_bins: int = 10              # rate bins of the MIR monitor (>= 2); not hashed under the spectrum monitor
    monitor_shuffles: int = 5           # label shuffles for the corrected MIR and the chance level (>= 1); not hashed under the spectrum monitor
    monitor_kind: Literal["mir", "spectrum"] = "mir"   # which monitor runs (monitor.make_monitor); hashed only as "spectrum"; "spectrum" needs monitor_int > 0
    optimizer: Literal["adam", "sgld"] = "adam"
    beta: float = 1.0                   # SGLD inverse temperature (> 0); ignored, and not hashed, for adam
    sample_start: int = 0               # burn-in: epoch of the first posterior sample (<= n_epochs); hashed only off 0
    sample_int: int = 0                 # mixing interval: epochs between samples; 0 draws none; > 0 needs SGLD; hashed only off 0
    member_noise: bool = False          # SGLD only: each member's noise from its own stream; required by sample_int > 0; hashed only when True
    neg_lambda: float = 0.0             # negativity penalty neg_lambda/(2 beta) * sum min(phi(h), 0)^2 (>= 0); logged as neg_l2 and hashed only when > 0; refused by the mean-field solve, the linear theory and the Gibbs sampler
    max_sample_bytes: int = 20 * 10**9  # largest sample store a run may write (checked at run start); never hashed
    batch_size: int | None = None       # None: full batch on the dataset; an int: online learning, a fresh batch per member per step (see "Online learning" under train.py);
                                        # hashed only when set; Config refuses it for a task without a per-step sampler (tasks.ONLINE_TASKS) and with data.center
    # online (property): batch_size is not None. refuse_online(train, reader) raises OnlineUnsupportedError (a ValueError) for an online run:
    #   the mean-field solve, the linear theory, the Gibbs sampler, the spatial mean-field inputs, the continuation and the solve stages call it
    # samples_on (property): sample_int > 0. sample_start > 0 with sample_int = 0 is refused (it would be ignored)
class MeanFieldConfig(BaseModel):      # the problem: the equations being solved
    n_points: int | None = None         # solve on the first n_points training points (X=x[:n_points]); None: all of them
                                        # for the exact linear solve only; the sampled solve takes SAMPLED_DEFAULT_POINTS = 100
                                        # (MeanFieldConfig.points(P, phi); ValueError above P).
                                        # Hash: the exact solve hashes the field as given (unset and an explicit value equal to P
                                        # differ); a sampled solve hashes an unset field as SAMPLED_DEFAULT_POINTS (unclamped, so
                                        # hashing never raises), equal to the explicit value, and moves with the constant
    beta: float | None = None   # None: train.beta for SGLD, 1 for Adam (meanfield.resolve_beta)
    prior_scale: float | None = None; alpha: float | None = None   # None: follow the network (meanfield.network_constants)
    learning_prefactor: float | None = None; rate_tilt: float | None = None
    solver: SolverConfig = SolverConfig()
    def hash_payload(self) -> dict      # what enters section hashes (see the cache section above)
    # before-validator: a flat section in the pre-split layout (solver keys next to the problem keys) loads, its solver
    # keys moved into `solver`; a key given both flat and in `solver` is a ValidationError naming it
class SolverConfig(BaseModel):        # how it is solved
    sampler: Literal["hmc", "importance"] = "hmc"
    # Algorithm 1 (defaults = notebook cell 25 / solve() signature)
    n_outer: int = 300; n_inner_max: int = 30; inner_tol: float = 1e-2; inner_tol_mc: float = 2.0
    eta_phi: float = 0.05; eta_phihat: float = 0.05; eta_max: float = 0.25; eta_grow: float = 1.1
    max_backtrack: int = 8; eta_min_rel: float = 1e-3; max_div_frac: float = 0.02
    max_h2_growth: float = 10.0; eps_collapse: float = 1e-2
    max_h2_prior_ratio: float = 100.0   # ||h||^2/P above this x the prior's is unhealthy (hashed only off 100)
    max_mc_err_growth: float = 10.0  # MC error per transition above this x the point before's
    # is unhealthy (hashed only off 10). max_mc_err (an absolute MC-error bound, 1) is retired:
    # RETIRED_SOLVER_FIELDS keeps it in the hash at 1; a config.json holding it loads only at 1
    project_tilt: bool = True; tilt_floor: float = 0.05; max_rel_step: float = 0.1
    # step control (STEP_CONTROL_FIELDS, hashed when not at STEP_CONTROL_LEGACY; see meanfield.py "Step control").
    # eta_max caps only the outer step size; the inner one is capped by eta_max_phihat, so a smaller inner step is set
    # there, not through eta_max
    inner_step_control: Literal["health", "progress"] = "progress"; eta_max_phihat: float = 0.25
    phi_step_scale: Literal["trace", "kernel"] = "kernel"; inner_start: Literal["previous", "target"] = "target"
    # STEP_CONTROL_LEGACY ("health", 1, "trace", "previous") with eta_max = 1 is the plain Algorithm 1
    # (tests/pinned_runs.LEGACY_STEP_CONTROL reproduces its pinned solves bit for bit)
    tilt_tripwire_resid: float = 0.9; tilt_tripwire_steps: int = 3   # not hashed: the tilt tripwire (see solve), not a convergence test
    pd_floor_rel: float = 1e-8; inv_floor_rel: float = 1e-4
    # sampler runs (HMC-only: n_chains, n_leap, eps0, target_accept, adapt_rate, precondition; also max_div_frac, eps_collapse)
    n_chains: int = 2048; n_trans: int = 2; n_trans_outer: int = 5; n_leap: int = 10
    eps0: float = 0.05; target_accept: float = 0.75; adapt_rate: float = 0.05
    warmup_trans: int = 200; sample_dtype: Literal["float32", "float64"] = "float32"
    jitter_rel: float = 1e-6; precondition: bool = True
    # importance sampling (read only when sampler="importance")
    n_importance_samples: int = 4096    # fresh draws per transition (n_trans / n_trans_outer transitions per run)
    importance_proposal_scale: float = 1.0   # s > 0: proposal N(0, s^2 Sigma)
    min_ess_drop: float = 0.1           # in (0, 1]: a step after which ESS / draws < min_ess_drop x that of the point before is reverted
    min_ess_frac: float = 0.01          # in [0, 1]: ESS / draws every accepted point must reach, else InadequateSamplerError
    init: Literal["lazy", "gaussian", "net"] = "lazy"; n_init_samples: int = 20_000
    log_int: int = 5; save_int: int = 10; seed: int = 0
class AnalysisConfig(BaseModel):
    n_grid: int = 25            # p in the notebook: test grid is n_grid x n_grid
    n_components: int = 10      # PCA components per layer
    plot_layer: int = 0         # layer whose neuron maps are drawn
    n_cols: int = 8             # columns in the neuron-map grid
class Config(BaseModel):
    data: DataConfig = DataConfig(); net: NetConfig = NetConfig(); train: TrainConfig = TrainConfig()
    meanfield: MeanFieldConfig = MeanFieldConfig(); analysis: AnalysisConfig = AnalysisConfig()
    spatial: SpatialConfig | None = None   # the spatial weight prior (fct.spatial); None -> weight L2 norm
    device: Literal["auto", "cpu", "cuda"] = "auto"
    dtype: Literal["float32", "float64"] = "float64"
    is_whitened: bool   # property: spatial is set and its parametrisation is "whitened"; the one test of the parametrisation
    def section_hash(self, *sections: str) -> str   # sha256 of canonical JSON of those sections AND the top-level dtype (and `MODEL_VERSION` when `net` is a section, `MEANFIELD_ACTION_VERSION` when `meanfield` is, `hashed_loss_version(train)` when `train` is: `LOSS_VERSION`, or `RATE_FREE_LOSS_VERSION` at `rate_lambda = 0`), first 12 hex chars; >=1 section required
        # with `train`: optimizer/beta dropped for adam; the `spatial` section added only when it is set
        # every field of HASH_OMITTED_AT_DEFAULT dropped while at its default ("Fields added after artefacts existed")

def default_config() -> Config
def load_config(path: Path) -> Config          # raises on unknown keys / bad types
def save_config(cfg: Config, path: Path) -> None   # indent=2, sorted keys
def resolve_device(cfg: Config) -> torch.device   # "auto" -> cuda if available else cpu
def resolve_dtype(name: str) -> torch.dtype
```

`task` selects the generator and only that task's fields are read; the fields of other tasks are ignored but still enter the cache hash (changing one makes an existing data cache stale). Fields are range-constrained (sizes and intervals >= 1, rates and scales > 0, `target_accept` in (0,1), `tilt_floor` in [0,1); `D_in` must be even for the position task with `embedding="fourier"`; for `linear_teacher`, `D_in` (the number of features m of both x and y) must exceed `n_latents`; `max_objects` >= 0 while `n_latents`, `grid_size`, `n_motifs` are >= 1; `latent_min < latent_max` (per latent; a list bound has `n_latents` entries); `max_objects <= grid_size**2`, `n_motifs <= 511`, and for `object_action` / `what_where` `D_in` must equal the fixed 2*G*G / 81), and `load_config` raises `ValidationError` naming the field.

## activations.py

```python
PHI: dict[str, Callable]   # {"relu": torch.relu, "tanh": torch.tanh, "sigmoid": torch.sigmoid, "id": identity}
def get_phi(name: str) -> Callable          # KeyError with the valid names
def phi_prime(phi: Callable) -> Callable    # the notebook's _phi_prime_factory: analytic for relu/tanh/sigmoid/id (phi' = 1), autograd otherwise
```

## cache.py (I/O layer)

```python
class StaleCacheError(RuntimeError)
def cache_paths(cache_dir: Path) -> CachePaths     # dataclass with config, data, train, meanfield, analysis, figures sub-paths
def save_artefact(path: Path, payload: dict, config_hash: str) -> None    # adds "config_hash", makes parent dirs, torch.save
def load_artefact(path: Path, expected_hash: str, device) -> dict          # weights_only=True; raises StaleCacheError on mismatch
def load_or_compute(path, expected_hash, compute: Callable[[], dict], device) -> dict
def latest_checkpoint(dir: Path, prefix: str = "ckpt_") -> Path | None
def write_checkpoint(ckpt_dir: Path, prefix: str, step: int, payload: dict, config_hash: str, width: int = 6) -> Path
    # writes ckpt_dir/<prefix><step:0{width}d>.pt, then removes ckpt files with the same prefix and a LOWER step
    # (train uses the default width=6; meanfield passes width=5)
```

## data.py

```python
@dataclass(frozen=True)
class Dataset:      # defined in tasks.py, re-exported by data.py
    x: Tensor   # (P, D_in)
    y: Tensor   # (P, D_out)  (position task: (P, d))
    Q: Tensor | None        # (D_in, d) orthonormal map for embedding="linear", else None
    period: float | None    # Fourier period = y.max() - y.min() used at generation time, else None
    factors: dict[str, Tensor] | None = None       # name -> (P,) ground-truth factor: int64 = categorical labels 0..C-1, floating = continuous
    groups: dict[str, list[str]] | None = None     # group name -> factor names; the unit over which modularity is scored (a factor that is its own group is a singleton group)
    extras: dict[str, Tensor] | None = None        # tensors needed to draw further examples of the task

def fourier_embedding(y, D, period) -> tuple[Tensor, Tensor]      # verbatim from the notebook
TASKS: dict[str, TaskSpec]     # the one registry: "position" (defined in data.py) plus tasks.TASK_SPECS
def task_dims(cfg: DataConfig) -> tuple[int, int]                 # (TASKS[cfg.task].input_dim(cfg), .output_dim(cfg)); position: (cfg.D_in, cfg.d)
def check_dataset_sizes(cfg: Config, dataset: Dataset) -> int        # D_out of dataset; ValueError unless its P and D_out are cfg.data's (the solves' guard)
def make_dataset(cfg: DataConfig, device, dtype) -> Dataset       # TASKS[cfg.task].generate; position = notebook position_task, seeded by torch.Generator(cfg.seed)
def embed(y_new: Tensor, dataset: Dataset, cfg: DataConfig) -> Tensor   # same embedding as the dataset (linear: y@Q.T; fourier: dataset.period); position task only (ValueError for other tasks)
def grid_targets(half_width: float, n_grid: int, device, dtype) -> Tensor  # (n_grid**2, 2) meshgrid 'ij' flattened as in notebook cell 13
def get_dataset(cache_dir: Path, cfg: Config) -> Dataset          # cache-or-compute at CACHE_DIR/data/dataset.pt, hash = section_hash("data"); persists x, y, Q, period, factors, groups, extras
def get_latent_lattice_dataset(cache_dir: Path, cfg: Config) -> Dataset   # tasks.latent_lattice_dataset(cfg.data, get_dataset(cache_dir, cfg)); no cache file of its own
```

Every task draws from a CPU `torch.Generator` seeded with `cfg.seed` and moves the result to the device, so
the data never depends on the device. `D_in` of `object_action` and `what_where` is fixed by the task
(2*G*G and 81): `DataConfig` rejects a different `D_in`, with a message naming the `data.D_in` to set. The position task's factors are `y0`, `y1`, ... (the columns of
`y`, floating), each a singleton group.

## tasks.py

`TaskSpec` (frozen dataclass) bundles `input_dim(cfg)`, `output_dim(cfg)`, `validate(cfg)` (raises
`ValueError` for a config the task cannot generate) and `generate(cfg, device, dtype) -> Dataset`; the sizes
that the config validates, `task_dims` reports and the generator produces all come from it. `TASK_SPECS`
holds the three tasks below; `data.TASKS` adds the position task. `DataConfig` calls `validate` of its task
(`D_in > n_latents`; `max_objects <= grid_size**2` and `D_in = 2*G*G`; `n_motifs <= 511` and `D_in = 81`) and
the generators call it again to protect direct calls. tasks.py imports `fct.config` only for type checking,
because the config imports `TASK_SPECS`.

```python
def linear_teacher(cfg, device, dtype) -> Dataset   # Q = period = None
    # Z (P,k) independent, column i uniform on [lo_i, hi_i] (lo_i + (hi_i - lo_i) * rand; scalar bounds keep the one-line formula bit for bit, the default [-1, 1] is 2 * rand - 1; list bounds scale each column by its own lo_i, width_i); W_X, W_Y (m,k) iid N(0,1/k), m = cfg.D_in; x = Z W_X^T, y = Z W_Y^T, both (P,m)
    # teacher = "orthonormal": W_X, W_Y replaced by the Q of torch.linalg.qr(W, mode="reduced") of the same draws,
    # each column's sign fixed so diag(R) >= 0 (a zero diagonal counts as +1): canonical, a function of the Gaussian
    # draws (column j has positive overlap with W[:, j]) independent of LAPACK backend and dtype, not Haar-distributed.
    # W^T W = I_k; same random stream, so Z is the Gaussian teacher's. Scale: a Gaussian column has norm ~ sqrt(m/k),
    # an orthonormal one norm 1, so the variance of each feature of x and y falls by about k/m
    # orthonormal_scale = "variance_matched": W_X, W_Y multiplied by sqrt(m/k): W^T W = (m/k) I, feature variance as Gaussian
    # center: z_mean = Z.mean(0) subtracted from Z (exactly) before x, y; extras also holds z_mean (absent otherwise)
    # factors z0..z{k-1} (float; the centred latents when center); one singleton group per latent; extras W_X, W_Y
def object_action(cfg, device, dtype) -> Dataset   # Q = period = None
    # G x G grid, cell = row*G + col; agent cell uniform; #objects uniform on 0..A; distinct object cells drawn
    # uniformly from ALL cells (an object may sit under the agent); ValueError if A > G*G
    # x = [one-hot agent cell (G*G), binary object map (G*G)] (P, 2*G*G); y = optimal action (P, 5)
    # factors: position (int64 in [0,G*G)), object_{i} (int64 0/1), action_{stay,up,down,left,right} (int64 0/1)
    # groups: position, objects (all object_i), actions (all action_*); extras empty
def optimal_actions(agent_rc: Tensor (P,2) int, objects: Tensor (P,G,G) bool) -> Tensor (P,5) float32
    # columns [stay, up, down, left, right], up = row-1, down = row+1, left = col-1, right = col+1; Manhattan
    # distance. stay = 1 iff no objects or the agent is on one; otherwise stay = 0 and a move is 1 iff it stays on
    # the grid and lowers the minimum distance to the object set by exactly 1 (ties and diagonals give several 1s)
def what_where(cfg, device, dtype) -> Dataset   # Q = period = None
    # 9x9 micro-grid = 3x3 macro-grid of 3x3 cells; library = the 511 non-empty binary 3x3 patterns; the m
    # motifs are chosen uniformly without replacement (ValueError if m > 511); `where` uniform on 9 macro-cells
    # (row-major) and `what` uniform on m, independent; x (P,81) row-major micro-grid, pixel (3R+r, 3C+c) =
    # motif[r*3+c] inside macro-cell (R,C), zero elsewhere; y (P, 9+m) = [one-hot where, one-hot what]
    # factors where, what (int64), each a singleton group; extras motifs (m,9) in the dataset dtype
TASK_SPECS: dict[str, TaskSpec]   # linear_teacher, object_action, what_where
def resample(cfg, reference: Dataset, seed, device, dtype) -> Dataset
    # fresh samples of the task `reference` came from, data seed `seed` != cfg.seed (ValueError otherwise, and for
    # a task that is not one of the three). The generators draw the task definition (linear teacher W_X, W_Y;
    # what-where motif set) from the same stream as the samples, so the new samples are re-expressed with the
    # definition in reference.extras (object_action has none: the new seed is enough). Generators are unchanged. A centred
    # linear teacher's new points (and factors) subtract reference.extras["z_mean"], the TRAINING mean (a fixed affine map).
class Batch(NamedTuple): x; y                  # one step's samples, (n, D) or (B, n, D); read through .x / .y like a Dataset
ONLINE_TASKS: dict[str, sampler]                # the tasks online learning supports: toy, linear_teacher
def draw_batches(cfg, reference: Dataset, n, gens) -> Batch   # (B, n, D): member b's from gens[b] alone. Its RNG calls, reductions (norm),
    # transcendentals (u^(1/d)) and matmuls run per member on shapes independent of B; only products and sums are batched, so member b's
    # samples are bit for bit those of draw_batch(gens[b]) on the CPU and CUDA (tested with sectors of dim 1, 3, 5 and odd n; a batched CPU
    # pow rounds by buffer position); draw_batch is it for one generator
def draw_batch(cfg, reference: Dataset, n, gen: torch.Generator) -> Batch
    # n fresh samples of the task's law, drawn on gen's device in reference.x's dtype (no loop over samples, no CPU round trip), with the
    # fixed structure of reference.extras: toy -> the sector balls (_uniform_ball) mapped by S and M; linear_teacher -> latents uniform on
    # [latent_min, latent_max] mapped by W_X, W_Y (a centred reference is refused). ValueError for another task. The per-step sampler of
    # online learning; `resample` draws a whole dataset from a data seed instead (it redraws, then discards, S and M or the maps)
def latent_lattice_dataset(cfg, reference: Dataset) -> Dataset
    # linear_teacher only (ValueError naming the task otherwise; ValueError if reference.extras lacks W_X / W_Y): one
    # row per point of the product of the triples (lo_i, (lo_i + hi_i)/2, hi_i), lo_i / hi_i = latent i's bounds (a scalar bound is shared), 3^k rows, z0 slowest and the last
    # latent fastest, each latent's values in the order (lo_i, mid_i, hi_i); x = z W_X^T, y = z W_Y^T with the reference's maps; factors z0..z{k-1}, singleton groups,
    # extras = reference.extras; device and dtype of reference.x; with extras["z_mean"] the lattice values are shifted by it
    # (x, y and the factors), like every held-out point
```

## model.py

```python
class MLP(nn.Module)   # the notebook's net: __init__(D_in, D_out, N, L, g, phi, device, dtype, generator=None, whitening=None, init_std=1.0); forward(x) -> (H (P,L,N), Z (P,D_out)) with Z = phi(H[:, -1]) @ V / N, a linear readout of the last layer's post-activations (MODEL_VERSION 2); weight_l2()
class EnsembleMLP(nn.Module)   # B MLPs batched over a leading member axis: U (B,N,D_in), J_k (B,N,N), V (B,N,D_out); __init__(members: Sequence[MLP]) copies and stacks them
    # forward(x (P,D_in)) -> (H (B,P,L,N), Z (B,P,D_out)); weight_l2() -> (B,); member(b) -> MLP (a copy of member b's weights); B, device, dtype properties
    # forward: batched matmuls with contiguous (B,P,.) results, each scale factor on the smaller of weight and result
Net = MLP | EnsembleMLP                                  # MLP.B = 1 (class attribute), so `net.B` works for both;
    # member_axes: leading axes indexing members (MLP 0, EnsembleMLP 1), which train.per_member reduces around
class Whitening(nn.Module)                               # net.whitening: (S_rows, S_cols) per parameter name as NON-persistent buffers (follow .to(device, dtype), not in the state dict); whiten(name, xi) = S_rows xi S_cols; None for a plain net
def effective_weights(net) -> {"U" | "J.k" | "V": W}    # the weights the forward pass uses: the parameters themselves (same tensors) for a plain net, S_rows xi S_cols under whitening; what every reader of trained weights reads
MLP.from_weights(U, J, V, g, phi, whitening=None, gain=1.0, b=None, c=None) -> MLP   # an MLP holding the given parameters (no copy, no random draw); member() uses it
MLP.bias_l2(), EnsembleMLP.bias_l2() -> 0-d / (B,)        # sum of squares of b and c (per member); ValueError without biases (fct.model.bias_items)
def member_seed(seed: int, b: int) -> int                # member 0: seed itself; b > 0: first 8 bytes (little-endian) of sha256("fct.model.member:<seed>:<b>")
def make_net(cfg: NetConfig, D_in: int, D_out: int, device, dtype, whitening=None, init_std=1.0, members=None) -> Net   # cfg.B = 1: an MLP, parameters N(0, init_std^2) drawn on CPU from a local torch.Generator seeded with cfg.seed;
    # cfg.B > 1: an EnsembleMLP whose member b is drawn from a generator seeded with member_seed(cfg.seed, b); then moved to device (no global RNG touched); phi = get_phi(cfg.phi)
    # whitening: the factors of fct.spatial.whitening_factors; train.make_net_from_config passes them with init_std = weight_lambda ** -0.5 under spatial.parametrisation == "whitened"
    # members: a range (default range(cfg.B)) of the members to build, in order: member j of the result is member members[j] of the whole ensemble bit for bit (an MLP if the range holds one); how an extension builds the members it adds
```

Biases (`net.bias`, docs/issues/toy-net-bias.md and toy-bias-prior.md). A net with biases holds "b" (L, N) and "c"
(D_out,), parameters after U and V and before the J list, both starting at 0 (no random draw, so a seed gives the same
weights with or without them):

    h^1 = U x / sqrt(D_in) + b_1,   h^{l+1} = g J_l phi(h^l) / sqrt(N) + b_{l+1},   Z = c_r V^T phi(h^L) / N + c / sqrt(N).

c is divided by sqrt(N) (N the last hidden layer's width) so that the fit's curvature in it under `0.5 N mse` is
`1 / D_out`, like a weight's, instead of `N / D_out`, which would cap the SGLD step; it is not multiplied by the readout
gain c_r. The biases are not weights: `weight_l2` and `effective_weights` leave them out. Their prior is a separate loss
term, `bias_prior_coefficient(train) * bias_l2` with `bias_l2 = sum_l |b_l|^2 + |c|^2` and the coefficient
`1 / (2 beta bias_var)` (beta as for the weight prior), so the SGLD law holds every bias `N(0, bias_var)` at every beta
and Adam's loss the ridge `|b|^2 / (2 bias_var)`. It makes the law proper in b for every phi, so SGLD with biases needs
no rate penalty. For b, the prior and the rate term's pull (`rate_lambda P / 2 |b|^2` for phi = id) stand in the
ratio `1 / (rate_lambda P bias_var)` at every beta. The data curvature in c is `beta / D_out` in the law against the
prior's `1 / bias_var`: an offset carried by c is fitted to the fraction `(beta / D_out) / (beta / D_out + 1 / bias_var)`,
a third at Adam's beta = 1 with D_out = 2 (tests/test_bias_prior.py).

## train.py

```python
def compute_loss(net, x, y, coefficients: LossCoefficients, weight_penalty=None) -> tuple[Tensor, dict[str, Tensor]]   # None: the net's own weight_l2
    # ensemble: every part is (B,), member b's own, and the returned loss is the SUM over members (so member b's gradient is its own loss's)
    # loss = 0.5*N*mse + coefficients.prior*weight_l2 + coefficients.rate*rate_l2 (+ coefficients.neg*neg_l2 when neg > 0); callers pass
    #   loss_coefficients(cfg.train) = (train.weight_lambda / (2 beta), train.rate_lambda / (2 beta), train.neg_lambda / (2 beta))
    #   (beta = law_beta(optimizer, beta): train.beta under SGLD, 1 under Adam); anything but a LossCoefficients raises TypeError
    # weight_l2 = weight_penalty(net): the sum of squares of every parameter by default, the spatial prior
    #   sum_l tr(M_post W_l M_pre W_l^T) from make_weight_penalty when cfg.spatial is set (see "Spatial weight prior in training")
    # rate_l2 = phi(h)^2 summed over samples, neurons and layers (as in the notebook), so it grows with P;
    #   with LossCoefficients.per_sample (online: loss_coefficients sets it from train.online) rate_l2 and neg_l2 are means over the
    #   samples (rows of x) instead, so every data term is a batch mean; the full-batch path is unchanged bit for bit
    # a net with biases adds coefficients.bias * bias_l2 (loss_coefficients: 1 / (2 beta bias_var)), logged as bias_l2 only then;
    #   a prior, so never divided by the samples online
WeightPenalty = Callable[[Net], Tensor]   # 0-d for an MLP, (B,) for an ensemble
def per_member(net, t, reduce=torch.sum) -> Tensor   # reduce over every axis but the member axis (all axes for an MLP)
def make_weight_penalty(cfg: Config, net: MLP) -> WeightPenalty   # MLP.weight_l2 if cfg.spatial is None or its parametrisation is "whitened" (the plain |xi|^2), else the spatial prior for net's sizes, dtype and device
    # for SGLD refuses a step N lr the prior's stiffest curvature cannot take, on every path (the plain and the whitened prior have stiffness 1),
    #   and for a net with biases a step N lr / (2 beta bias_var) >= 1 on the bias prior,
    #   naming lr, N and the bound on lr; ValueError if the net's parametrisation is not the config's
def prior_stiffness(factors) -> float   # max over parameters of lambda_max(M_rows) lambda_max(M_cols): the prior's curvature is 2 prior_coefficient times it along its stiffest direction (1 under whitening)
def make_net_from_config(cfg: Config, D_in, D_out, device, dtype, members=None) -> Net   # members as in make_net; the one place a Config becomes a net: make_net of cfg.net (standard-normal z), under net.init "prior" scaled by weight_lambda ** -0.5 and, under the penalty, correlated by floored_whitening_factors; under whitening with whitening_factors(build_spaces(cfg.spatial, ...)) as the net's factors
def largest_hessian_eigenvalue(loss_fn, params, max_iter=300, seed=0) -> float   # the most positive Hessian eigenvalue, by Lanczos with full reorthogonalisation on Hessian-vector products (double backward), in float64; converged when the top Ritz pair's residual is below HESSIAN_RTOL (1e-8, or 64 eps of the dtype) of the largest Ritz value, else ValueError ("did not converge"); an ensemble's block-diagonal Hessian gives the largest over members; local generator, parameters and .grad untouched
def spatial_weight_penalty(net, factors: dict[str, tuple[Tensor, Tensor]]) -> Tensor   # sum over parameters of tr(M_rows P M_cols P^T)
    # returns a dict of detached 0-d tensors: mse, weight_l2, rate_l2, loss (`train` calls .item() only on log epochs)
History = dict[str, list]     # keys: epoch, mse, weight_l2, rate_l2, loss  (logged every log_int epochs); plus neg_l2 with neg_lambda > 0 and bias_l2 with net.bias; plus grad_norm, param_msd for SGLD; plus the monitor_* keys below when monitored
def train(cfg: Config, dataset: Dataset, net: MLP, cache_dir: Path, log=print,
          monitor: Callable[[MLP], dict[str, list]] | None = None) -> tuple[MLP, History]
    # resume from latest CACHE_DIR/train/ckpt_*.pt (net + optimiser + history + epoch + RNG state); return final.pt directly if present
    # checkpoint every save_int epochs and at the end (final.pt); hash = section_hash("data","net","train")
    # monitor: required exactly when cfg.train.monitor_int > 0 (ValueError otherwise, before anything runs)
    # ValueError, before anything runs, if the net's parametrisation is not the config's (whitening factors exactly when cfg.is_whitened)
    # a fresh SGLD run under "whitened" first estimates lambda_max of the loss Hessian at the initial net (largest_hessian_eigenvalue),
    #   raises (naming lr, N, lambda_max and the bound on lr, before any checkpoint) if N lr * lambda_max >= 1, and logs "SGLD step check: ..." otherwise
    # train.sample_int > 0: logs the sample store's size and refuses one over max_sample_bytes, then writes train/samples/ (see "Posterior samples")
def train_from_config(cfg: Config, dataset: Dataset, cache_dir: Path, log=print, monitor=None) -> tuple[MLP, History]
    # make_net_from_config(cfg, the dataset's x and y widths, resolve_device(cfg), cfg.dtype), then train(...); shared by `fct train` and the experiment
def load_trained(cache_dir: Path, cfg: Config, device, dtype) -> tuple[Net, History]   # rebuilds the net with make_net_from_config (the config's net section and, under "whitened", its whitening factors; sizes from the saved U and V) and loads final.pt's state dict into it (history incl. monitor_* keys); raises FileNotFoundError if absent
    # an EnsembleMLP and an ensemble history when cfg.net.B > 1 (load_latest_checkpoint likewise)
def select_member(net: Net, history, member: int | None = None) -> tuple[MLP, History]   # a single net passes through (member None or 0);
    # an ensemble needs member (ValueError if None, IndexError out of range) and gives net.member(member), member_history(history, member)
def member_history(history, member) -> History          # every entry but epoch / monitor_epoch indexed by member: a single network's history
def extend_trained(cfg, dataset, cache_dir, log=print, monitor=None) -> tuple[Net, History]   # grow train/final.pt (b0 members, written under cfg with net.B = b0) to cfg.net.B; see "Growing an ensemble"
def append_members(old: dict, new: dict) -> dict        # pure: the payload of old's members followed by new's (state dict, Adam moments, every per-member history entry concatenated; epoch / monitor_epoch must agree; a single network counts as one member); ValueError if they do not fit
def trained_member_count(path) -> int                   # members of a train artefact (1 for a single network), from its U alone; ValueError if unreadable or not a net
def extension_seed(seed, b0) -> int                     # the global-RNG seed of an extension's staging run: first 8 bytes of sha256("fct.train.extension:<seed>:<b0>"); b0 >= 1
def staging_dir(train_dir, b0, B) -> Path; remove_staging(train_dir, log=print, keep=None)   # train/extend_<b0>-<B>/ (half-open); delete, logging each, every staging directory but `keep`
def with_ensemble_size(cfg, B) -> Config                # cfg with net.B = B
def load_trained_members(cache_dir, cfg, device, dtype) -> tuple[Net, History]   # load_trained of the members final.pt holds, whatever cfg.net.B says (a pending extension's b0)
def train_hash(cfg) -> str                              # section_hash("data", "net", "train"): the stamp of every train artefact (checkpoints, final.pt, samples)
def member_noise_seed(seed, b) -> int                   # seed of member b's SGLD noise generator under member streams: first 4 bytes of sha256("fct.train.member_noise:<seed>:<b>")
def uses_member_noise(tc) -> bool                       # SGLD with train.member_noise: each member's noise from its own generator (sgld.MemberNoise), not the global stream
def member_parameter_count(net) -> int                  # parameters of one member (of the whole net for an MLP)
def load_samples(cache_dir, cfg=None, members=None) -> SampleSet   # lazy reader of train/samples/ under cfg (default config.json); see "Posterior samples"
def sample_net(cfg, sample, member=None, device=None, dtype=None) -> Net   # the EnsembleMLP of one sample epoch, or member's MLP, in the config's dtype; feeds large_data.observables
SHARED_HISTORY_KEYS = ("epoch", "monitor_epoch")         # the history keys without a member axis
```

Online learning (`train.batch_size`, `fct/online.py`; docs/issues/online-learning.md). With `batch_size` set, every
step draws, for each member, a fresh batch of `batch_size` samples from the task's law (`tasks.draw_batch`, with the S, M
or teacher maps of the dataset) instead of training on the dataset. The contract:

- The loss. Each data term is the batch mean (`LossCoefficients.per_sample`), an unbiased estimate of its expectation
  under the law; the prior and every coefficient keep their 1/(2 beta) convention. With n = batch_size, w, r, nu the
  weight, rate and negativity lambdas, R the prior's form and phi_- = min(phi, 0):
      L_t = (N/2) (1/(n D_out)) sum_{p in B_t} |y_p - f(x_p)|^2 + (w/2beta) R + (r/2beta) (1/n) sum_p sum phi^2 + (nu/2beta) (1/n) sum_p sum phi_-^2,
  A net with biases adds the bias prior (1/(2 beta bias_var)) (sum_l |b_l|^2 + |c|^2) to both, unchanged: a prior, not a data term.
  E[L_t] = L_pop, and SGLD targets exp(-beta L_pop) = exp(-(beta N/2) E[mse] - (w/2) R - (r/2) E[sum phi^2] - (nu/2) E[sum phi_-^2]).
  The mse was a mean in the full-batch loss too; the rate and negativity terms were sums over the P samples, so at equal
  rate_lambda the online tilt is P times weaker (r_online ~ P r_full at equal strength).
- SGLD keeps its step N lr, its noise 2 step / beta and its run-start checks: the prior check is unchanged, and the
  whitened loss check takes the per-sample loss on the evaluation set. With minibatch gradients SGLD is approximate: the
  gradient noise adds step^2 C / n per step (C the per-sample gradient covariance) to the injected 2 step / beta, so the
  stationary law is exp(-beta L_pop) only while step beta lambda_max(C) / (2n) << 1.
- Steps. One epoch is one step (one batch per member); n_epochs, log_int, save_int, monitor_int and the sample schedule
  count steps. The logged parts are the step's batch estimates (rate_l2 per sample), not evaluation-set values.
- The evaluation set. The dataset (data.P samples of data.seed, data/dataset.pt as before) is the run's evaluation set and
  holds the task's fixed structure; training never reads its x or y; the monitor, the analyses and the SGLD start check
  read it. data.P is its size.
- Streams. Member b draws from its own generator on the net's device, seeded by `online.data_stream_seed(data.seed,
  train.seed, b)` (4 bytes of a sha256): its data depend on b alone. `data_stream_seeds` refuses two members on one stream
  and a stream on data.seed (mod 2^32), which on the CPU could replay the evaluation set. An ensemble's batches are
  stacked (B, n, D), and `EnsembleMLP.forward` takes x (B, P, D_in), member b's at index b, besides a shared (P, D_in).
- Resume and extension. `rng_state["data_streams"]` holds the members' generator states (refused by a run of the other
  kind), written before the step draws, so resume is exact. `append_members` concatenates them; the staging run of an
  extension keeps train.seed under Adam online (as under member noise), so its new members equal a from-scratch run's.
  Under SGLD on the global noise stream an extension is never bit for bit a from-scratch run, online or not.
  `train._check_stream_seeds` refuses a stream seed equal to train.seed or to a member's noise seed.
- Readers. The large-data readers (`large_data_view.experiment_settings`), a large_data experiment with a
  `train.batch_size` axis and `lrtune.evaluate_setting` refuse online runs; the report names the evaluation set
  (`SettingResult.scored_on`).
- Refusals: the theories of one fixed dataset raise `OnlineUnsupportedError` before any file access (see config.py).

Ensembles (`net.B > 1`). One run trains B copies of the network that share the dataset and differ in their initial
weights (`member_seed`; member 0 is exactly the single network of the same `net.seed`, and member b does not depend on
B) and their SGLD noise (iid per element from the one global stream, so members' noises are independent; a run that
sets `train.member_noise` gives each member a stream of its own instead, see "Posterior samples"). The loss is
the sum of the members' losses, the spatial prior applied per member (`spatial_weight_penalty` returns (B,)), so the
gradient of member b is exactly that of its own loss; Adam's moments are elementwise and `SGLD(member_axis=True)`
updates elementwise, so members do not interact: an ensemble equals its members trained separately, to round-off
(`tests/test_ensemble.py`). Every logged history entry (`mse`, `weight_l2`, `rate_l2`, `loss`, `grad_norm`,
`param_msd`) is a list over members; `epoch` is not. The monitor is called on each member (`net.member(b)`), so each
`monitor_<key>` entry is a list over members of lists over layers; `monitor_epoch` has no member axis. The log line
prints `B=<B> mean (min..max)` of each part. Checkpoints hold the batched state_dict (same keys, a leading B axis)
and the Adam moments of the same shapes; resume is exact as for a single network.

B = 1 keeps the unbatched `MLP` (parameters without a member axis) and its code path, so every existing cache, reader
and pinned number is unchanged: `tests/test_train_pins.py` reproduces a tiny Adam run and an SGLD run with a spatial
prior, written before `net.B` existed, bit for bit (hash, every checkpoint, final file). A batched B = 1 would have
changed every state_dict shape and cache. Readers that analyse one network call `select_member` and so refuse an
ensemble unless given a member: `spatial_exp.load_exp_run(chosen, member=None)` takes one; the CLI's trained-net
commands, `report.load_setting_result`, `exp_view.load_setting_data` and `lrtune.evaluate_setting` refuse; the
mean-field `solve` raises for an ensemble. The experiment's solve stage solves an ensemble setting for the theory
alone, once, without a network (`run_theory_meanfield`, see "The theory-only solve of an ensemble"), trained or not.

Growing an ensemble. The members of an ensemble are its SGLD chains (each also yields several posterior samples when
`train.sample_int > 0`, see "Posterior samples"), so an experiment that is done can be given more members
without retraining the ones it has: `fct exp extend ROOT --by K` (`exp.extend_experiment`) rewrites exp.json with
`B + K`, and `exp run` (or the SLURM array, unchanged) then calls `extend_trained` for every setting whose final.pt
holds b0 < B members, adding K = B - b0. The contract:

- Members b0 .. B-1 are built by `make_net_from_config(cfg, ..., members=range(b0, B))`, so their initial weights are
  those of a from-scratch run of B (`member_seed` does not depend on B), and train as an ensemble of their own (an
  `EnsembleMLP`, also for K = 1) with `train`'s machinery in `train/extend_<b0>-<B>/`, under the staging config (`net.B = K`,
  `train.seed = extension_seed(train.seed, b0)`) whose hash stamps the staging checkpoints: an interrupted extension
  resumes from them exactly, RNG state included. The monitor (`make_monitor`, of `train.monitor_kind`: MIR or
  spectrum) is built from the setting's config, so it sees each new member exactly as a from-scratch run would.
- Then `append_members` concatenates, along the member axis, the state dict (exactly the parameters: a whitened net's
  factors are non-persistent buffers rebuilt from the config), Adam's moments, and every history entry but
  `SHARED_HISTORY_KEYS` (which must agree), so each per-member list has B entries and each `monitor_<key>` entry (MIR
  or spectrum, per-layer lists of each member) a member axis of B; the RNG state stays the old run's. final.pt is
  replaced (atomically) by the result stamped with `train_hash` of the new config: it IS the B-member artefact, and
  `net.B` stays in the train hash, so no existing cache changes hash. Then the old run's leftover periodic
  `train/ckpt_*.pt` (stamped with the b0 hash; nothing resumes from them; `remove_stale_checkpoints` deletes every
  checkpoint whose hash is not final.pt's) and the staging directory are deleted, each removal logged; a crash in
  between leaves a done setting, whose leftover stale checkpoints and staging directory the next `run_setting`
  removes (logged). A single network (b0 = 1) gains its member axis on append. A staging checkpoint without a member axis (a
  block of one written when K = 1 trained as an `MLP`) is refused with the fix: delete `extend_<b0>-<B>/` and rerun.
- Equality with a from-scratch run of B. Under Adam (no noise) the new members equal members b0 .. B-1 of a
  from-scratch run bit for bit, history and monitor records included (`tests/test_ensemble_extend.py`), whenever the
  old run is an ensemble (b0 >= 2), for any K >= 1: a block of one is trained as an `EnsembleMLP` of one member
  (`make_net(batched=True)`), whose batched forward pass is its row of a larger ensemble's bit for bit. This is
  verified on the CPU; on a GPU cuBLAS may choose different kernels by batch count. When b0 = 1
  the old run is an `MLP`, whose forward pass differs from the batched one by round-off, and (a B = 1 run is not
  given a member axis) the extended ensemble is only as close as that is propagated: under SGLD it equals the
  from-scratch one to round-off (~1e-15 in float64 over 2000 epochs; a float32 store may differ in the last bit);
  under Adam it starts at round-off but m / sqrt(v) amplifies it (1e-3 relative after 2000 epochs in a measured
  case), so there it does NOT equal a from-scratch run. The same holds under SGLD
  with member noise streams (`train.member_noise`; `tests/test_sgld_samples.py`), whose staging run keeps
  `train.seed`. Otherwise under SGLD the noise is ONE
  global stream over the whole ensemble, so a from-scratch run of B gives member b a slice of draws of shape (B, ...) that no
  run of fewer members can reproduce. The staging run therefore draws from a stream of its own (`extension_seed`;
  reseeding with `train.seed` would hand the new members the old members' noise rearranged, and with K = b0 their first
  noise exactly, which a test checks): the new members start from the same weights as the from-scratch ones
  (everything recorded before the first step agrees bit for bit) and are independent samples of the same law, equal in
  distribution, not bit for bit. The old members are bit for bit what they were.
- Status. `setting_status` (train) counts members: done needs final.pt's hash to be the config's AND B members; a
  final.pt of b0 < B members carrying the hash of the config with `net.B = b0` is partial (a pending extension);
  anything else, more members than B included, is stale, and `run_setting` refuses a final.pt of more members than B
  with an `ExpError` before writing anything (an ensemble only grows).
- Readers. A pending extension is partial but is not a run part-way: its train/ may hold the old run's last periodic
  checkpoint, stamped with the b0 hash. The readers of partial settings therefore check for final.pt first and show
  the b0 members it holds (`load_trained_members`), all n_epochs in: `report.load_setting_result` (one network, so for
  b0 = 1; provisional, with a note saying the extension is pending) and `phase_view.load_phase_run` (an ensemble;
  ValueError if final.pt holds a single network). Like a checkpoint, a final.pt that cannot be read or is stale (a
  running extension replaces it when it appends) is reported in a note (`SettingResult.note`, `PhaseRun.note`), not
  raised.
- config.json follows exp.json's `net.B` (`exp._write_or_reconcile_config`) unless `exp._net_B_refusal` objects,
  with an ExpError naming net.B and the fix: an original run is part-way (its checkpoints were written for the old
  B: set B back, let the run finish, then `exp extend`), final.pt is unreadable, or it holds more members than the new
  B. So an extension can be backed out: once the extension job has stopped (crashed, or been cancelled), B set back to
  b0 in exp.json takes config.json back with it, the setting is done again, and its abandoned staging directory is
  removed (logged). Backing out while the job still runs would let it append to final.pt afterwards. Only the "B"
  value need be edited: the base_B the first extension recorded stays, and base_B == B reads as not extended.
- The first extension records `base_B`, the B before it, in exp.json; later extensions keep it. An experiment
  extended before `base_B` existed has none, so its extended B passes for the base; so does one re-initialised with
  `exp init --force`, which writes a new experiment and drops `base_B` (deliberately: the new experiment may be
  another preset or B, and an old base_B would not describe it). For either, set the base by hand in the
  linear-ring notebook (`BASE_B`).
- `extend_experiment` refuses (ExpError, exp.json unchanged) `K < 1`, an experiment with a `net.B` axis (even one of a
  single value, as in the `phase_transition` preset: the value is in every directory name and in the exp hash), and
  any partial setting: a run part-way wrote its checkpoints for the old B, and a pending extension would no longer
  match a larger B (run them first). Settings not yet trained simply train B + K members from scratch.
- The solve stage. An ensemble's solve is the theory alone, keyed by `theory_hash` (the solve hash at net.B = 1), so
  growing the ensemble leaves it done; a B = 1 setting's solve (made with its net, under the same key) is also read
  as the theory once the setting is extended.

Posterior samples (`train.sample_int > 0`, `fct/samples.py`). Each SGLD chain (ensemble member) yields several
posterior samples: the parameters of every member at the epochs `samples.sample_epochs(train)` = sample_start,
sample_start + sample_int, ... <= n_epochs (the state at the start of epoch e, after e steps; e = n_epochs is the
final state), each written to `train/samples/sample_<epoch:06d>.pt`. The contract:

- A file holds `{"epoch", "net_state_dict"}` with every parameter in float32 on the CPU (whatever the training dtype)
  and a leading member axis (of 1 for a single network), stamped with `train_hash` like every train artefact, so a
  stale sample raises `StaleCacheError` when loaded. It is written after the epoch's checkpoint and before its monitor
  call and step (the sample of n_epochs after the last step, before final.pt).
- Config. `sample_int = 0` (default) draws none and writes no `samples/` directory; `sample_start > 0` with
  `sample_int = 0`, `sample_start > n_epochs`, and samples under Adam are refused at load (Adam's states are an
  optimisation path, not draws from a stationary law). Sample epochs need not be multiples of `save_int` or
  `log_int`: a resumed run restarts at its checkpoint epoch c and rewrites every sample at an epoch >= c, bit for bit
  (the run from c is deterministic given the checkpointed RNG states), so any schedule resumes exactly.
- Member noise streams (`train.member_noise`, an explicit switch, not implied by sampling).
  With `member_noise = true` under SGLD, member b's noise comes from a generator of its own seeded by
  `member_noise_seed(train.seed, b)` (a 32-bit seed: the first 4 bytes of a sha256, the whole of what a CPU
  `torch.Generator` keeps; `member_noise_seeds` refuses a run whose members' seeds coincide, naming them, at
  ~B^2/2^33 odds; `sgld.MemberNoise`; the generators' states are checkpointed in `rng_state["member_noise"]`), not from
  the global stream. Member b's chain then depends on b alone, so an extended ensemble equals a from-scratch one bit
  for bit, with or without samples (for b0 >= 2 and any K >= 1, on the CPU; for b0 = 1, a single
  network being an `MLP` whose forward pass is not the batched one, to round-off: float64 ~1e-15, float32 stores may
  differ in the last bit). With `member_noise = false` (the default) SGLD keeps
  the global stream, bit for bit with the pinned `train_sgld.pt`, and an extension's new members draw from
  `extension_seed`: new samples of the same law, not bit for bit. Sampling (`sample_int > 0`) requires the switch
  (refused at load, the message says to set `member_noise = true`); the switch under Adam is refused (Adam draws no
  noise). It is hashed only when true, so no existing cache changes meaning. A checkpoint written under one value is
  refused under the other (the hash differs; `_restore_member_noise` also refuses a payload of the other noise rule).
  Switching it on changes the realisation of the chains (the law is the same).
- Resume. `samples.check_store` at the start of every run (fresh or resumed at epoch `start`): a file at an epoch off
  the schedule is refused (ValueError naming it), and every scheduled sample before `start` must exist
  (FileNotFoundError) with the run's hash (StaleCacheError): the run will not pass that epoch again. Files from
  `start` on are rewritten.
- Extension. The staging run (`train/extend_<b0>-<B>/`, its `train.seed` the run's under member streams) writes its own
  samples; after it finishes, `samples.merge_sample` concatenates each epoch's staged members after the old ones and
  stamps the file with the B-member hash, before final.pt is replaced. A file already carrying the new hash with B
  members is left alone, so an extension interrupted mid-merge finishes the merge when run again.
- Disk budget. Before training, `samples.check_budget` logs n_samples x B x parameters per member x 4 bytes and raises
  ValueError (with that number) above `train.max_sample_bytes` (default 20 GB, never hashed); an extension checks the
  grown B before training its staging run. The budget is per setting and covers the final store: not the peak during
  an extension (old store + staging copy + a temporary file) nor the sum over an experiment's settings. exp reconciles
  config.json to the current budget when it changes (the field is not part of the "differs" test).
  Per-member noise streams cost ~2x the time per step at B ~ 1000 on a GPU.
- Readers. `train.load_samples(cache_dir, cfg=None, members=None) -> samples.SampleSet` (cfg defaults to config.json)
  lists the epochs (`.epochs`, `len`) reading only each file's hash (a mixed store fails at open); indexing or
  iterating loads one file per sample, a `Sample(epoch, members, params)` with params of leading axis `members`,
  checked against the hash; a slice gives the `SampleSet` of those epochs; `members=` reads through a memory map. A finished run
  (final.pt present) must have every sample, a running one a gap-free prefix of the schedule (ValueError naming the
  missing file). `train.sample_net(cfg, sample, member=None)` builds the `EnsembleMLP` of that epoch (an `MLP` for one
  member, or `member`'s) through `make_net_from_config` in the config's dtype, which `large_data.observables` takes.

Cost: an ensemble is one batched run, measured in `docs/issues/ensemble-training.md` (`jobs/bench_ensemble.py`). It is
faster than B singles on the GPU and at the phase-transition preset's sizes on the CPU, but SLOWER than a loop of B
singles on the CPU when the activations are large (P 2048: about 2x slower; deep tanh nets: on par), because its
elementwise passes over (B, P, N) tensors leave the cache.

SGLD (`train.optimizer = "sgld"`, `fct/sgld.py`). `train.lr` is intensive: the step is `dt = N * lr` with `N = net.N`
(`config.sgld_step`, the one place lr becomes a step). In the loss the data term's curvature per weight is `O(1/N)` (the
readout `V^T phi / N`), so `N lr` keeps the data dynamics N-independent; the prior's curvature per weight,
`weight_lambda / beta`, does not shrink with N, so at a fixed lr a large N meets the prior step bound (below). N enters
in `train._make_optimiser`, not in the optimiser: the `SGLD(params, lr, beta, member_axis=False, noise=torch.randn_like)`
optimiser's own argument (torch's name `lr`) is the step `dt` itself, so its saved state holds the step taken and
`param_msd / (2 dt)` stays the effective temperature. It takes the full-batch
Euler-Maruyama step `theta <- theta - dt * grad L + sqrt(2 * dt / beta) * N(0, I)`, `dt = N * lr`, where `L` is the
unchanged `compute_loss`. Its stationary law is `p(theta) ~ exp(-beta L)` as `dt -> 0`; at finite `dt` the stationary
variance on a quadratic of curvature `c` is `1 / (beta c (1 - dt c / 2))`. The noise is drawn from the global torch
generator (`noise=torch.randn_like`, injectable for tests), whose state is checkpointed, so a resumed SGLD run equals an uninterrupted one exactly; `member_axis=True` (ensembles) makes `last_msd` per member. `optimizer="adam"`
(default) is unchanged. SGLD histories carry two extra per-logged-epoch keys: `grad_norm` (L2 norm of the full gradient of
the step) and `param_msd` (squared displacement of the step, averaged over parameters; `param_msd / (2 N lr)` is an
effective temperature that tends to `1/beta` when the noise dominates the drift). Run descriptions (`ring_view.describe_run`,
the spatial and phase-transition notebooks) print `config.lr_text`: the lr and, under SGLD, the step N lr, so the
intensive lr is never read as the step; the notebooks' step-check tables use the step N lr.

Migrating SGLD experiments to the intensive lr (`fct/exp_migrate_lr.py`, `python -m fct exp migrate-lr ROOT`). An exp.json
written when the step was `lr` keeps every setting's step when its `lr` (and every value of a `train.lr` axis) is divided
by its N: `intensive_lr(step, N)` is `step / N` when `N * (step / N) == step` in floating point (always for a power-of-two
N), else the float within two ulps of it that is, with the shortest decimal text; when no float is (about one random
(step, N) pair in ten for N not a power of two), the nearest, and that setting's step moves by an ulp, so its runs are
reported and left stale. The converted exp.json gains `sgld_step_version` (below). The command then carries the runs
of every setting whose step is kept over: every `*.pt` in a setting's `train/`, `meanfield/` and `analysis/` stamped with its old hash
(`section_hash(..., sgld_step_version=1)` of the old config, for each ensemble size up to B, since a final.pt awaiting
an extension carries its own size's hash) is re-stamped with the new hash, nothing else in it touched; config.json
takes the new lr, setting.json the new exp hash and axis values, and a setting directory whose name holds an lr value
is renamed; an artefact with any other hash is stale under both rules and left as it is (reported). exp.json is the
authority on the rule (`save_exp` validates the experiment again, so a `model_copy` cannot write an unmarked SGLD
exp.json): `ExpConfig.sgld_step_version` (`config.SGLD_STEP_VERSION`) must be stated by every exp.json
that trains a setting with SGLD (its `optimizer`, or a `train.optimizer` axis value), so one without it is old and
`load_exp` (every command) refuses it, naming `exp migrate-lr` and the hand edit (divide lr and any `train.lr` axis
by N, add the field); a version other than the current one is refused too. `exp init` writes it for an SGLD
experiment (`exp.mark_sgld_step_rule`) and every SGLD preset states it; an Adam exp.json omits it and never needs
it, so Adam texts are unchanged. It enters no hash and no directory name, so every exp hash and setting directory is
unchanged by it. The migration therefore converts a folder without runs too (only its JSON files change). It
refuses, changing nothing: an exp.json that states the rule already; an Adam experiment (nothing to do); a `net.N`
axis (one shared lr cannot keep each N's step: such an experiment is re-initialised); a `train.optimizer` axis; an
extension in progress (a `train/extend_*` staging directory); and, as a consistency check, an artefact stamped with
the new-rule hash of the unconverted lr; a setting.json of another experiment is left alone and reported. Re-stamped
artefacts are read onto the CPU and written back so (every reader maps an artefact onto its own device).
`plan_lr_migration`
reads and checks everything and writes nothing; `apply_lr_plan` converts each setting (artefacts, config.json,
setting.json, rename) and writes exp.json last, so an interrupted run is finished by running the command again.
Notebook caches named by a train hash (`exemplar.exemplar_dirs`, `spatial_view.cache_dir_for`) are not migrated: an
SGLD notebook run trains again.

Mapping to `Latex/sections/01_setup.tex`. The Latex trains `d(theta) = -grad L_tex dt + sqrt(2/beta) eta` with
`L_tex = N/(2Pn) sum (f - y)^2 + (1/beta) P_weight + (1/beta) P_rates`, i.e. `p ~ exp(-beta L_tex)`. The repo loss is
`L = 0.5 N mse + weight_lambda / (2 beta) weight_l2 + rate_lambda / (2 beta) rate_l2` (`weight_l2` is the spatial prior when one is set; `beta = 1` for Adam) and `mse` is the mean over the P*n entries, so the data
terms agree and `beta L_tex = beta (0.5 N mse) + P_weight + P_rates`. SGLD on `L` at inverse temperature `beta` samples
`exp(-beta L) = exp(-beta 0.5 N mse - weight_lambda/2 weight_l2 - rate_lambda/2 rate_l2)`. The Latex regulariser
strengths are therefore `P_weight = weight_lambda/2 weight_l2` and `P_rates = rate_lambda/2 rate_l2`, both independent of `beta`: `rate_lambda` is the notes' `r` (`G = r I`). `beta` sets only the noise; `N lr` is the step
size `dt`.

#### Prior scaling convention

The weight prior enters the loss as `weight_lambda / (2 beta) * tr(M_post W M_pre W^T)` per layer (the iid prior `K = M = I` included: the plain L2 is
`weight_lambda / (2 beta) * sum W^2`), where `beta` is `train.beta` under SGLD and 1 under Adam (`fct.train.prior_coefficient`). The `1/beta` cancels the `beta` of the
stationary law, so `vec(W) ~ N(0, K / weight_lambda)` for every `beta` (`K = M^-1`); only the data term carries the `beta`. The rate penalty follows the same rule: it enters the loss as `rate_lambda / (2 beta) * sum phi^2` (`fct.train.rate_coefficient`), so `beta L` carries `(rate_lambda / 2) sum phi^2` for every `beta` and `rate_lambda` is the notes' rate coefficient `r`. The recorded `weight_l2` and `rate_l2` histories are the raw sums
(no coefficient), so they do not depend on `beta`. Consequences for the mean-field constants (`fct.meanfield.network_constants`, for the standard-normal-parametrised
weights and the 1/N readout), which are the solver's defaults whenever `MeanFieldConfig` leaves them unset (`beta` is `train.beta` under SGLD, 1 under Adam; an explicit value of any field wins):

| constant | value for `exp(-beta L)` |
|---|---|
| `prior_scale` | `1 / weight_lambda` |
| `alpha` | `weight_lambda P d_out / beta` |
| `rate_tilt` | `rate_lambda` (from `exp(-rate_lambda/2 sum phi^2)`) |
| `learning_prefactor` | `1 / (2 prior_scale) = weight_lambda / 2` (the kernels are unscaled) |

All four are exact for SGLD. Under Adam there is no Gibbs distribution; the Adam loss is the `beta = 1` case, so its prior is `weight_lambda/2 weight_l2`, its rate penalty `rate_lambda/2 rate_l2`, and the solver uses `beta = 1`.

All `weight_lambda` values in this document, the presets and the notebooks are stated under this convention. A value chosen under the previous convention (loss prior `weight_lambda * form`) maps to the same effective loss by multiplying by `2 beta` for SGLD and by 2 for Adam (`beta = 1`); the library default is therefore `2e-4` (was `1e-4`), the spatial notebook's `60` (was `3e-3`, `beta = 1e4`) and the exemplar's `0.2` (was `1e-2`, `beta = 10`). `rate_lambda` values are likewise stated as the notes' `r`; the values in the presets and notebooks were kept, so their rate penalty in the loss is `1 / (2 beta)` of what it was under `LOSS_VERSION` 4 (a half under Adam).

Monitor hook: `monitor(net)` is called under `torch.no_grad()` with the global RNG state restored afterwards,
at the START of every epoch e with `e % monitor_int == 0` (after e's periodic checkpoint, before its step; so e = 0
records the initial net) and once more after the last step with e = `n_epochs` (the trained net; never a duplicate).
Each call appends e to `history["monitor_epoch"]` (list[int]) and, for every key `k` of its result, the value to
`history["monitor_<k>"]` (one entry per call). Every call must return the same keys. A checkpoint written at epoch e
does not yet hold e's entry; the resumed run records it, so resuming reproduces the uninterrupted history exactly.
With `monitor_int == 0` the history keys and values are those of an unmonitored run.

## monitor.py

```python
Monitor = Callable[[MLP], dict[str, list]]                      # train.Monitor
def make_monitor(dataset: Dataset, cfg: Config) -> Monitor      # the maker train.monitor_kind names: "mir" or "spectrum"
def make_mir_monitor(dataset: Dataset, cfg: Config) -> Monitor  # ValueError if dataset.factors is None
def make_spectrum_monitor(dataset: Dataset, cfg: Config) -> Monitor   # ValueError if dataset.factors is None or latent_basis refuses them
def spectrum_record(H (P, L, N), U (P, K)) -> dict[str, list[Tensor]]  # one record of the spectrum monitor, pure
def spectrum_records(history: History) -> Tensor (R, B, L, K + 1, N)  # monitor_spectrum stacked; B = 1 for a single network; ValueError without spectrum records
SPECTRUM_MONITOR_KEYS = ("spectrum", "hex", "theta_hist")
```

`make_monitor` is how `run_setting` and `python -m fct train` build the monitor, so the choice is made in one place.

The docstring of `make_mir_monitor` owns the contract (the keys `MIR_MONITOR_KEYS`, their meaning and the settings
used); `MIR_MONITOR_KEYS` is exported from `monitor.py`. One call runs the net on `dataset.x`, takes the rates phi(H)
of every hidden layer and gets each layer's numbers from one `layer_mir_report` call. The history keys are
`monitor_epoch` plus `monitor_<key>` for each of those keys, each a list over calls of lists over layers; for an ensemble, of lists over members of lists over layers (`train` calls the monitor on every member).

Cost: per layer a call bins the rates once and makes 1 + `monitor_shuffles` mutual-information passes (the raw
estimate plus one per shuffle, shared by the bias correction and the chance level), so it grows linearly with L,
`monitor_shuffles`, P, N and the number of factors. Measured (CPU, float64, 16 torch threads, N=256, L=5, P=4096, relu,
`monitor_bins=10`, `monitor_shuffles=5`): about 1.5 s per call on `object_action` (G=5; 3 factor groups) and 0.22 s on
`what_where` (m=8).

The spectrum monitor (`train.monitor_kind = "spectrum"`) measures what `spectrum.py` defines. It builds the latent
frame `U = latent_basis(dataset.factors).U` once, when the monitor is made, so data without latents `z0..z{K-1}` or
with symmetric latents (no mean direction) raise `latent_basis`'s ValueError before training starts. A call runs
`net(dataset.x)` with no input noise and returns `spectrum_record(H, U)` of the pre-activations H (for `phi = "id"`
equal to the rates). Every value is a list over hidden layers of CPU tensors:

| key          | per layer                 | what                                                                    |
|--------------|---------------------------|-------------------------------------------------------------------------|
| `spectrum`   | (K+1, N) float32          | `mode_spectra`: rows 0..K-1 the latent modes, row K the null mean       |
| `hex`        | (2,) float32, K >= 3 only | Re, Im of `hexatic_moment(t2, t3)`, the contrasts of the tuning maps     |
| `theta_hist` | (36,) int64, K >= 3 only  | `theta_histogram(t2, t3)`                                               |

So `monitor_spectrum` stacks to (records, layers, K+1, N), and to (records, members, layers, K+1, N) for an ensemble;
`spectrum_records` returns the latter for both (B = 1 for a single network), and its last record is the final state.
`SPECTRUM_MONITOR_KEYS` lists the keys of a K >= 3 record; for K < 3 a record holds `spectrum` alone. `hex` and
`theta_hist` are recorded for every K >= 3 but are meaningful only at K = 3: for K >= 4 the contrast directions
u_2..u_K have near-degenerate singular values, so `(u_2, u_3)` is an arbitrary plane of that space.
The moment is stored complex, not as its modulus, and the histogram as counts, because those average and sum across
records and members; the statistic is |<e^{6 i theta}>| of a mean moment. Records are float32 because a
full-size run holds (K+1) N L floats per record per member over thousands of records (4 x 64 x 4 x 4000 = 4.1 x 10^6,
16 MB per member as float32); the powers are computed in the run's dtype and only stored in float32. The records
along one run are a diagnostic of burn-in and mixing (`record_sem` with its `reliable` mask), not an estimator; the
monitor only records. A call draws nothing from any RNG. The readers of the MIR history (`report.load_results`,
`report.load_setting_result`, `lrtune.evaluate_setting`) refuse a spectrum experiment through
`monitor.require_mir_monitor`, saying that it records spectra, not MIR.

## hmc.py

```python
def sym(A), project_pd(A, floor_rel), relative_fro(A, B), kernel_alignment(A, B)   # notebook helpers
class SingleSiteHMC      # verbatim port; plus
    def state_dict(self) -> dict      # h-coordinates chain state (float64), log_eps, prev_summary, counters -> all tensors / scalars
    def load_state_dict(self, d) -> None
# pure pieces of the single-site density, shared with importance.py (SingleSiteHMC's methods call them):
def jittered_prior(Sigma, jitter_rel) -> (Sigma_j, chol, inv); def tilt_and_grad(h, M, lambda_r, phi, phi_prime, psi_is_phi) -> (U, u)
# psi_is_phi: psi = phi(h), which the solver uses on every layer; False gives psi = h, a Gaussian tilt kept for closed-form sampler checks
def psi_psi_rel_mc_err(psi_psi, psi2_psi2, n_eff); def stein_mismatch(h_h, h_u, Sigma)
def tilt_rule(phi, psi_is_phi) -> "gaussian" | "bounded" | "relu"   # by activations.tilt_class; ValueError for an activation without a rule
def project_tilt(M, delta, lambda_r, phi, psi_is_phi, Sigma_chol, Sigma_inv); def normalisability_margin(M64, Sigma_inv, lambda_r, phi, psi_is_phi)
# by tilt_rule: "gaussian" (psi = h, or a linear phi such as activations.identity): Sigma^-1 + Q > 0, exact, Q = M (+ lambda_r I
# for a linear phi), projected as Sigma^1/2 Q Sigma^1/2 >= -(1 - delta) I; "relu": the same condition and projection with
# Q = M + lambda_r I, the all-active orthant's (see "The relu tilt rule" below); "bounded" (tanh, sigmoid): no projection, the
# margin is lambda_min(Sigma^-1). The margin is lambda_min(Sigma^-1 + Q). An admissible M is returned unchanged.
@dataclass(frozen=True) class OrthantCheck: n_orthants; n_violated; worst_min_eig; fraction_violated (property)
def relu_orthant_check(Sigma_inv, M, lambda_r, max_P=20, chunk=2**14) -> OrthantCheck   # diagnostic / test oracle, never called by the solver
```

**The relu tilt rule.** With psi = phi = relu the exponent on the orthant whose active set is S is
h^T Sigma^-1 h + h_S^T T_SS h_S (T = M + lambda_r I). `project_tilt` enforces positive definiteness of Sigma^-1 + T, like
the Gaussian rule and delta-scaled as Sigma^1/2 T Sigma^1/2 >= -(1 - delta) I. Its exact content: the Gaussian density that
equals the relu one on the all-active orthant is normalisable. For the relu density it is neither necessary nor sufficient:
- it over-cuts: on the all-active orthant normalisability needs only strict copositivity of Sigma^-1 + T, so a tilt whose
  offending direction has mixed signs is normalisable and still cut. Learning tilts -2c A Y Y^T A with centred targets are
  of this kind;
- it under-cuts: the other orthants are not checked, so non-normalisable tilts are admitted (hand-built example in
  `tests/test_hmc.py`: Sigma^-1 = [[1, .8], [.8, 1]], M = diag(-.5, 10) passes the rule and the exponent is negative along
  h = (1, -.8); and on the exemplar, below). The samplers' Stein mismatch and ESS checks, the step validation (h^2 blow-up,
  divergences) and the tilt tripwire are meant to catch those, and on the exemplar they did not.
Measured on the exemplar's relu problem (`tests/test_relu_tilt.py`; P = 20, prior_scale 5, rate_tilt 0.02; the prior has rank
2, so a scan over the plane it spans decides normalisability, given a bound on the off-plane jitter that the test asserts):
- the learning tilt at the untilted prior's arc-cosine kernel (leading eigenvalue -0.93) is not normalisable; the rule cuts
  it to a normalisable one keeping 25 % of the leading eigenvalue (the orthant floor it replaced,
  lambda(T) >= -(1 - delta) lambda_min(Sigma^-1), kept 12 %). 0.4 x that tilt (-0.37, where the floor kept 31 %, the
  review's 33 %) is normalisable, and the rule keeps 59 % of it;
- with solver.eta_max = 0.1 (lazy start, HMC at the notebook's sizes; measured under the legacy step control, which
  `tests/pinned_runs.LEGACY_STEP_CONTROL` with eta_max = eta_max_phihat = 0.1 replays exactly) the rule admits
  non-normalisable tilts. At outer step 5 the inner ascent's trailing step goes to a tilt with margin +0.19 and plane
  minimum -0.007. With its outer-gradient run accepted unchecked (measured at ae3dd45, which has no such check) the chains escaped
  (h^2/prior 3e3), the next step backtracked 21 times, the Stein mismatch jumped to 1.14 and the residual went 1.3, 4.5,
  16, 63, 92; from step 55 to 79 the margin rode the delta floor (+0.005), the projection fired every step, and 17 of
  those 25 admitted densities were not normalisable while the Stein mismatch (0.05 to 0.6), h^2/prior (2 to 3.4) and the
  step validation flagged nothing. A tilt on the floor leaves the all-active direction a precision of about 0.005
  (standard deviation about 14 against the prior's about 3), on which HMC diverges. With the check, the outer-gradient
  run rejects that step (its h^2 growth alone, about 3e3, trips the check), retakes it at half size (plane minimum
  +0.03, h^2/prior 2.3), and none of the 80 tilts the solve goes on with is non-normalisable by the plane scan; the
  solve still runs away (fixed-point residual about 1, with excursions to 6, to step 39, then 7 to 80), so the guard
  does not settle the rule. This runaway is driven by the rule;
- the default-step solves (lazy and net start) admitted only normalisable tilts over the 40 outer steps scanned, and so did
  the eta_phi 0.01 (lazy) and eta_max 0.1 (net start) runs at their ends; those runaways have the step-control signature
  (Stein mismatch near 1 with a normalisable density, residual climbing to 30 to 200), though the projection still fires on
  about half the steps from 18 to 60 of the default net-start solve. They are `solver-inner-step-control`'s.
Regime: positive definiteness on the active units; expect it to cut part of a strong, mixed-sign relu tilt, and to admit,
once the iteration pushes a tilt to the delta floor, densities that another orthant makes non-normalisable.

`relu_orthant_check` is the per-orthant oracle: K_S = (Sigma_SS)^-1 + T_SS > 0 for every non-empty S (the minimum of the
exponent over the inactive coordinates is h_S^T K_S h_S). A pass proves normalisability; a violated orthant only flags,
because neither the inactive coordinates' minimiser nor h_S is held to the orthant's signs (an indefinite copositive K_S is
flagged too). The size of a flag says nothing either way: on the exemplar it flags 20 of the 2^20 orthants of the projected
analytic tilt (worst eigenvalue -0.003) and 2 % (worst -0.38) of a late net-start solve's Phi_hat, both normalisable by the
plane scan, and 619367 of 2^20 (worst -1.9) of the eta_max 0.1 solve's final Phi_hat, which is not. Cost: 2^P
eigen-decompositions of P x P matrices, batched by padding each K_S to P x P; about 15 s at P = 20 on a CPU, doubling per
unit, so P > max_P (20) raises ValueError. It is a diagnostic, not part of the solver loop.

## importance.py

```python
class ImportanceSampler(Sigma, M, lambda_r, phi, psi_is_phi, n_samples=4096, proposal_scale=1.0, jitter_rel=1e-6,
                        sample_dtype=float32, generator=None)
    # the solver-facing interface of SingleSiteHMC: run(n_trans, collect) -> (moments, diag), set_prior, set_tilt,
    # get_state / set_state (no state: None), state_dict / load_state_dict ({"sampler": "importance", counter};
    # an HMC state is a ValueError), tilt_and_grad, project_tilt, normalisability_margin
```

Each transition draws `n_samples` fresh, independent h = s L z from the proposal N(0, s² Σ) (s = `proposal_scale`,
s = 1 is the prior) and weights them by log w = ½(1 - s²)|z|² - U(h), U the tilt; a run self-normalises all its
transitions' weights together (log-sum-exp per batch, combined across batches) and accumulates the moments in float64.
A non-finite log weight raises `FloatingPointError`. `run(n_trans, collect)` always draws `n_trans` batches, as
`SingleSiteHMC.run` makes `n_trans` transitions; the solver warms an importance sampler up with one transition, since
independent draws have nothing to equilibrate. Diagnostics: `ess_frac` (Kish ESS (Σw)²/Σw² over the draws), `ess`, `max_weight` (largest normalised
weight), `h2_mean` (weighted), `prior_h2`, and with collect `psi_psi_rel_mc_err` (n_eff = ESS) and `stein_mismatch`;
the HMC-only keys (`accept`, `eps`, `n_divergent`, `n_reset`, `max_abs_dH`, `mean_abs_dH`, `rho1`, `h2_max`) are NaN.
When one draw dominates, the variance-based MC error reads ~0 (one point has no spread): weight collapse is detected by
`ess_frac` / `max_weight`, which is why the solver gates on the ESS (see meanfield.py).

**Limitation: the prior proposal is for small P and mild tilts.** Its ESS fraction is a property of the point being
sampled, not of the solver's step, and it falls roughly exponentially with P and with the tilt. Measured at the start of
a relu, L=2, beta=1e3 problem, layer 1: 0.08 at P=8, 0.03 at P=16, 0.0085 at P=48 (seed-dependent: 0.013 at seed 0), 2e-4 to 2e-3 at P=100 (the default
`n_points`). More draws do not raise the fraction. At realistic P use `sampler="hmc"`.

## meanfield.py

```python
def readout_activities(H (P, L, N), phi) -> list[Tensor (P, N)]   # psi = phi(h^l) per hidden layer; the last is what the output reads
@torch.no_grad()
def empirical_kernels(net, X) -> tuple[Tensor, Tensor]     # Phi_l = phi(h^l) phi(h^l)^T / N (L, P, P), and H (P, L, N)
@dataclass
class SolveResult: Phi: Tensor; Phi_hat: Tensor; history: dict[str, list]; samplers: list[SingleSiteHMC | ImportanceSampler]
class OuterSnapshot(NamedTuple): outer: int; history: dict[str, list]; Phi: Tensor; Phi_hat: Tensor
class NonlinearMeanFieldDeferred(NotImplementedError)        # phi is not the identity (until relu-tilt-rule is decided)
class SampledLinearSingleSiteDisabled(NotImplementedError)   # phi = id with meanfield.linear_single_site = "sampled"
def require_exact_linear(phi: Activation | str, cfg: MeanFieldConfig) -> None   # raises the two above; solve,
    # run_meanfield, `fct solve` (before the net is loaded) and exp.run_setting(stage="solve") (before anything is written) call it first
EXACT_HISTORY_KEYS = ("outer_step", "time", "exact_resid", "exact_step", "exact_eta", "exact_n_halved",
                      "exact_accel", "exact_error_estimate", "exact_learned", "exact_learned_resolved",
                      "exact_prior_converged", "s_det",
                      "train_mse_theory", "train_mse_net", "align_net", "dist_net")   # NET_KEYS only with a net
    # s_det = (gamma / 2) log det(I + Phi_L / alpha), the readout determinant term of the action at the sweep's kernels
    # (evaluated on the r x r range block; 0 at gamma = 0); the sampled history carries it too, next to trace_term and
    # learning_term
    # exact_accel: whether the sweep was an Anderson extrapolation (False for a damped Picard sweep: always under
    # linear_accel "none"; under "anderson" the first sweep and every sweep after a refused extrapolation).
    # linear_tol is a threshold on the residual, not on the kernels' error: at slow contraction (L >= 2 with a rate
    # tilt) the error is about residual / (1 - rho), rho the Picard map's contraction, ten to a thousand times
    # linear_tol; exact_error_estimate is that. Under "none" rho is the ratio of the last 10 residuals (NaN before
    # three sweeps, inf if they did not fall; unreliable while the damping is being halved, for oscillating residuals
    # and at round-off). Under "anderson" the residuals fall at the accelerated rate, not at rho, so the estimate is
    # residual / min |mu| (linear_meanfield.picard_amplification), mu the Ritz values of J - I, J the Picard map's
    # Jacobian, on the span of the extrapolation memory's iterate differences (Delta F ~ (J - I) Delta X): about
    # residual * ||(I - J)^-1||, 1 / (1 - rho) for one real slow mode. A diagnostic, not a bound: it can
    # understate for a non-normal J and after a restart.
    # exact_learned = ||Phi - Phi_prior|| / ||Phi|| per layer, Phi_prior the saddle point without data (the same
    # iteration at Y = 0, linear_meanfield.reference_saddle, solved first and logged, before history["time"] starts;
    # not the kernels at Phi_hat = 0, which (b) moves under a rate tilt). It relies on the two solves' errors
    # cancelling (they stop along the same slow direction; tested against a per-mode oracle), and is resolved
    # (exact_learned_resolved) only above linear_meanfield.learned_floor(error) = max(100 eps, 10 * error), error the
    # error estimates of the data and Y = 0 solves added (solver_error: the estimate, or the residual where it is not
    # yet defined). At or below it solve_linear warns (PriorToWorkingPrecisionWarning): the answer is the prior to
    # the precision of the solves.
    # Known consequence (PI to decide): under "none" this rule discards a real cancellation: on a slow L = 3 problem at
    # Y x 1e-4 the learned part is accurate to ~5e-7 relative yet flagged, the floor being ~10 x 1.1e-9; compare_bases
    # forces "none" and inherits it. No shipped preset is affected (learned parts 0.2-0.57, floors <= 9e-10). If the Y = 0 solve does
    # not converge, ReferenceSolveFailedWarning (with the reason), exact_prior_converged False and exact_learned NaN;
    # the data solve still returns or raises as usual
def solve(X, Y, L, lambda_w, lambda_r, phi, g, cfg: MeanFieldConfig, net=None, log=print,
          checkpoint_dir: Path | None = None, config_hash: str = "",
          on_outer: Callable[[OuterSnapshot], Any] | None = None,
          readout_gain: float = 1.0, allow_unhealthy: bool = False, *, gamma: float,
          spatial: SpatialMeanfieldInputs | None = None) -> SolveResult   # spatial: see "The spatial solve from a config"
    # The action (per N): S = -1/2 sum_l Tr Phi_l Phi_hat_l + c Tr[Y^T (alpha I + Phi_L)^-1 Y]
    #   + (gamma / 2) log det(alpha I + Phi_L) - sum_l log Z_l. The determinant term is what integrating out the
    # D_out readout columns leaves besides the data term (latex/notes/large_data_saddle_point.tex eq. 4.2), with
    # gamma = D_out / N; it changes only the last layer's conjugate, (c): Phi_hat_L = -2c A Y Y^T A + gamma A,
    # A = (alpha I + Phi_L)^-1, whose null-space block (lifted in closed form) is (gamma / alpha) I - 2c Y_n Y_n^T / alpha^2.
    # gamma is a required keyword (also of _solve_sampled, _make_problem and linear_meanfield.LinearProblem), so no
    # caller drops the term by omission; gamma = 0 is the N -> infinity limit at fixed D_out, run_meanfield passes
    # D_out / net.N. ValueError unless gamma is a finite real >= 0 (a bool or a string is refused). All P rows of X, Y
    # are solved on and alpha is computed from that P. Convergence: gamma A feeds Phi_L back into the last tilt with a
    # gain of about gamma (Phi_L / (alpha + Phi_L))^2 per sweep, harmless where alpha is comparable with the kernels.
    # At gamma near 1 with alpha far below them the damped Picard iteration's contraction per sweep tends to 1, and
    # alone (linear_accel "none") the Y = 0 reference solve and then the data solve can each run to linear_max_sweeps
    # before UnconvergedSolveError. (At L = 1 the per-mode saddle point is unique for every gamma.) The default,
    # linear_accel "anderson", accelerates the iteration (below) and converges there in tens to hundreds of sweeps.
    # The exact linear solve: require_exact_linear first, then `linear_meanfield.solve_linear` on the problem
    # constants (_make_problem). It iterates on the r x r range block of Phi0 (r = rank, eigenvalues above
    # linear_meanfield.RANK_RTOL = 1e-12 of the largest) and lifts the result; Phi_hat's null blocks come from the
    # closed-form block solution of (b), (c) (they affect no kernel). Line search: the saddle residual against the
    # largest of the last 10 accepted sweeps (`_acceptable`): a finite residual must be at most max(that, linear_tol);
    # an infinite one (the implied tilts not normalisable) is taken only while that window holds another; 50 of the last
    # 100 accepted sweeps with infinite residuals raise (`_check_infinite_residuals`, naming the layers).
    # Acceleration (linear_accel "anderson", `linear_meanfield._iterate`): a memory of the last linear_anderson_depth + 1
    # iterates Phi_hat and their fixed-point residuals G(Phi(Phi_hat)) - Phi_hat (all layers stacked, Frobenius
    # inner product, r x r blocks). A sweep is first tried as the type-II Anderson iterate
    # x + beta f - (Delta X + beta Delta F) theta, theta = argmin ||f - Delta F theta|| (truncated SVD, singular values
    # above ANDERSON_RCOND = 1e-10 of the largest), beta = the current damping (theta = 0 is the damped sweep). The
    # iterate is a combination of symmetric tilts, so symmetric; the kernels (a) of normalisable tilts are positive
    # definite by construction, so nothing needs projecting: an iterate whose tilts are not finite or not normalisable
    # is refused, as is one whose residual is not finite and below the current residual. A refusal restarts the
    # memory at the current point, preceded by the refused point when its residual is finite (it was evaluated
    # anyway, and without it the memory holds one difference after every refusal, which at a contraction close to 1
    # keeps missing by a little), and takes the damped sweep instead (with its halving and window rules). The
    # stopping rule (residual < linear_tol) is the same for both kinds of sweep: the residual is a property of the
    # point, not of how it was reached. Result: Phi, Phi_hat = G(Phi) (the tilts (b)/(c) of the returned kernels), a history
    # of EXACT_HISTORY_KEYS (one entry per sweep), samplers = []. UnconvergedSolveError at the damping floor, the sweep
    # cap, a prior that is not normalisable, or when the tilts keep failing to be normalisable
    # (`_check_infinite_residuals`). With checkpoint_dir: final.pt if present (logged "loaded finished
    # solve from ... (n sweeps)"), else solve and write final.pt = {"single_site": "exact", "meanfield_config",
    # "Phi", "Phi_hat", "history", "net_Phi"} plus the record (`_provenance`): "action_version", "n_points", "gamma",
    # the effective "prior_scale", "alpha", "rate_tilt", "learning_prefactor", and "readout_gain" while the cfg
    # leaves alpha or learning_prefactor to it. A final.pt whose record differs from the call's, or lacks an entry (an
    # earlier action), raises StaleCacheError; the record covers what a caller-supplied config_hash may not.
    # No checkpoints. on_outer is called after every sweep.
    # Cost: the iteration is r x r; the P x P pieces are the lift and the history, formed densely per sweep, which
    # stays a matter of seconds at the large_data P = 2048.
def _solve_sampled(...same signature...) -> SolveResult
    # The sampled solve, unreachable from the public API and kept, with its tests, in working order:
    # on_outer (default None: nothing changes): called after every outer step run in this call with an OuterSnapshot
    # (the step index, the history so far, Phi, Phi_hat), for live plots. The kernels and the history's lists are copies
    # (the history's numpy entries are shared, read-only); it draws nothing from the generator and runs after the
    # history entry and before the checkpoint, so results are bit-for-bit those without it (tests/test_meanfield_callback.py,
    # with the pins of tests/test_meanfield_pins.py). Not called for steps restored from a checkpoint, nor for a loaded
    # final.pt (no steps run). An exception it raises stops the solve.
    # Algorithm 1 exactly as the notebook, settings from cfg.solver; single-site expectations from one sampler per
    # layer, SingleSiteHMC (solver.sampler="hmc", bit-for-bit the pre-split solver) or ImportanceSampler ("importance").
    # A sampler run validates the step before it (backtracking): HMC on divergences / resets / step-size collapse,
    # importance on an ESS drop (ess_frac < min_ess_drop x the ess_frac of the accepted point before the step), both on
    # ||h||^2/P blow-up (growth > max_h2_growth since the point before, or above max_h2_prior_ratio x the prior's) and
    # an MC-error jump (per transition, > max_mc_err_growth x that of the point before; see
    # "Monte Carlo error" below). The outer-gradient run validates the inner ascent's trailing
    # step the same way (see "Outer-run health guard" below). An inner step is reverted at most
    # max_backtrack times since the layer's last accepted point. When backtracking cannot cure
    # a run, inner or outer,
    # UnhealthySolveError (a RuntimeError, a one-line error in the CLI, naming the failed checks and their values) is
    # raised before any final.pt is written.
    # Under importance sampling every accepted point (the initial point after
    # warm-up, each validated inner step, each outer-gradient run) must have ess_frac >= min_ess_frac, else
    # InadequateSamplerError (a RuntimeError) is raised before any final.pt is written: the ESS is a property of the
    # point, so backtracking cannot cure it, and carrying on would freeze the iteration at its start.
    # Tilt tripwire: when, in some layer, the largest Stein fixed-point residual of Phi_hat over the last
    # solver.tilt_tripwire_steps outer steps is >= solver.tilt_tripwire_resid, solve raises UnconvergedSolveError (a
    # RuntimeError) instead of returning, so no final.pt is written (the checkpoints stay). It catches a lost tilt (Phi_hat
    # near 0 has residual near 1), not non-convergence: an unconverged solve below it passes. The CLI (`solve`, `exp run`)
    # reports it as a one-line error. history["phihat_change_rel"] is NaN for a step from a zero tilt; the log prints
    # margin=n/a for a bounded phi.
    # With project_tilt, phi needs a tilt_rule (ValueError up front otherwise).
    # If checkpoint_dir is given, return its final.pt if present, else
    # resume from its latest ckpt_*.pt (ValueError if it was written with a net and `net` is None, or vice
    # versa); write ckpt_<outer:05d>.pt every cfg.save_int outer steps and final.pt at the end, which then
    # replaces the checkpoints; every checkpoint stores cfg.model_dump() as "meanfield_config" for provenance
def run_meanfield(cfg: Config, dataset: Dataset, net: MLP, cache_dir: Path, log=print, on_outer=None, allow_unhealthy=False, retry_no_saddle=False) -> SolveResult
    # raises require_exact_linear's errors first (net.phi, linear_single_site), then ValueError when the dataset's P or
    # D_out is not the config's (data.P, fct.data.task_dims), then ReadoutUnsupportedError
    # (net.readout not in {"N", "sqrt_D_over_N"}), then SpatialPriorUnsupportedError (a ValueError) when cfg.spatial is set for a solve
    # that is not the exact linear one, before touching the cache (unreachable while require_exact_linear refuses every other solve;
    # it keeps the sampled solver, which knows only the iid prior, from spatial configs once nonlinear solves are enabled);
    # `python -m fct solve` and `python -m fct exp run` (with or without --index) report each as a one-line error.
    # A spatial config of a linear net is solved with its spatial kernels (see "The spatial solve from a config" below)
    # constants of the action: prior_scale, alpha, rate_tilt (= rate_lambda) and learning_prefactor follow the network
    # (`network_constants`, beta = meanfield.beta or train.beta for SGLD / 1 for Adam); an explicit meanfield field overrides it.
    # X, Y = every training point by default for the exact linear solve (meanfield.n_points None; a sampled solve
    # takes SAMPLED_DEFAULT_POINTS and hashes it), so alpha = lambda_w P D_out / (beta c_r^2) is the
    # network's; an explicit smaller n_points solves the first n (a subset problem, alpha from those n), and logs one
    # line saying so. gamma = D_out / net.N. The readout gain, beta, gamma and the points are derived once, by
    # solve_settings(cfg, P, D_out), which _config_provenance uses too. lambda_w/lambda_r from cfg.train; phi/g/L from cfg.net
    # hash = section_hash("data","net","train","meanfield") (meanfield as hash_payload); returns final.pt if present, after
    # solve's hash, record and health audit (UnhealthyCacheError unless allow_unhealthy=True logs the findings);
    # NoSaddleError for a spatial solve that reaches no saddle point by its back-off, recorded in
    # meanfield/no_saddle.json and raised from it on a later call unless retry_no_saddle ("No saddle reached: a
    # recorded result")
def theory_hash(cfg) -> str   # meanfield_hash of cfg with net.B = 1: the key of the theory-only solve (= meanfield_hash for B = 1)
def run_theory_meanfield(cfg, dataset, cache_dir, log=print, allow_unhealthy=False, retry_no_saddle=False) -> SolveResult
    # run_meanfield with net=None under theory_hash, in CACHE_DIR/meanfield/final.pt: the theory of every member of an
    # ensemble, solved once; no NET_KEYS in its history. Same refusals and errors as run_meanfield
def load_theory_meanfield(cache_dir, cfg, device, allow_unhealthy=False, log=print) -> TheorySolve
    # load_meanfield's checks against theory_hash; TheorySolve(Phi (plain), C (= Phi without spatial kernels), Phi_hat
    # (the tilts G(Phi) of the last sweep), spatial: SpatialRecord | None, eta (the spatial record's, else the config's
    # linear_eta), n_points, history without NET_KEYS and with train_mse_net None, also when read from a B = 1 solve made
    # with its net). Per-mode moments are not saved: config_linear_problem + spatial_solution rebuild them.
    # load_meanfield / load_spatial_meanfield raise TheoryOnlySolveError (a ValueError) for an ensemble's theory-only
    # final.pt, naming load_theory_meanfield. All three raise NoSaddleError (with the record) for a solve that recorded
    # that it reached no saddle point
def linear_problem(X, Y, L, lambda_w, lambda_r, g, cfg: MeanFieldConfig, readout_gain=1.0, *, gamma, spatial=None) -> linear_meanfield.LinearProblem
    # require_exact_linear(identity, cfg) first; the problem solve iterates for these arguments (phi = id), built by the same code (_make_problem): for other
    # solvers of the same action (ansatz_meanfield), whose constants must be the exact solve's
def config_linear_problem(cfg: Config, dataset: Dataset) -> tuple[LinearProblem, IterationSettings]
    # the problem run_meanfield solves for cfg and its dataset (first n_points points) and cfg.meanfield.solver's
    # iteration settings, after run_meanfield's refusals in its order (_run_settings, shared with it); no file access; with a spatial section the spectral problem (Phi0 = X K_in X^T / D_in, the spatial kernels)
def net_kernels(net: MLP, dataset: Dataset, cfg: Config) -> Tensor   # (L, P, P) float64
    # the trained net's empirical_kernels on exactly the solver's inputs (same slicing code as run_meanfield)
    # the net evaluated in its own dtype; for the theory-vs-net kernels figure
def load_meanfield(cache_dir: Path, cfg: Config, device, allow_unhealthy=False, log=print) -> tuple[Tensor, Tensor, dict]   # Phi, Phi_hat, history
    # checked in the order hash, record, audit, completion: FileNotFoundError if there is no result, StaleCacheError if the
    # config (or MODEL_VERSION / LOSS_VERSION / MEANFIELD_ACTION_VERSION) changed or final.pt's record is not the one
    # run_meanfield writes for cfg (`_config_provenance`, from the config alone), UnhealthyCacheError if audit_history finds
    # the solve fails the health checks (allow_unhealthy=True logs and returns it); a sampled history is completed with NaN
    # columns (complete_history), as a restored checkpoint is
def check_cache_health(history: dict, solver: SolverConfig, where: Path, allow_unhealthy: bool, log) -> None   # the refusal / opt-out both loaders use
def audit_history(history: dict, solver: SolverConfig) -> list[str]   # one line per failing outer step and layer; [] when none
    # UnauditedCacheWarning per missing audited column; MalformedHistoryError for a history of neither solver
```

Step control (`SolverConfig` defaults; each part can be switched back, see the config section):
- Inner step (`inner_step_control="progress"`): a sampler run validates the inner step before it on sampler health
  and, in addition, on progress: a step after which the layer's inner residual ||<psi psi^T> - Phi|| / ||Phi|| exceeds
  the smallest residual accepted so far in that ascent by more than the convergence tolerance of the point before the
  step, max(inner_tol, min(inner_tol_mc x MC error, 0.5)), is reverted (tilt and chain state) and retried with half
  the step size, not below eta_min_rel x eta_phihat (a step at the floor is accepted, so Monte Carlo noise cannot
  stall the ascent; the floor also bounds halvings after a health revert, so a step that still breaks the sampler at
  the floor is retried there until max_backtrack raises; under "health" halving has no floor; the log says when a
  layer sits at it). The reference is the smallest accepted residual, not the last, so a run of small accepted rises
  cannot let the residual creep up; the margin is the tolerance because the residuals are noisy estimates (the
  smallest a lucky low one), and a strict "did not rise" ratchets eta_phihat down to its floor. The Monte Carlo part
  of the tolerance is capped at 0.5 (`meanfield.INNER_TOL_MC_CAP`): a kernel off by half its size is not converged
  however noisy its estimate, and uncapped, a pure-noise layer (MC error 0.98, residual 0.999) was reported converged.
  The step size grows by eta_grow only after an accepted step, up to `eta_max_phihat` (0.25) per layer. Without the
  progress test a step that took the residual from 0.04 to 0.42 was accepted, the chains lagged the tilt and the
  exemplar diverged.
- Outer step (`phi_step_scale="kernel"`): Phi_l -= eta Phi_l dS/dPhi_l Phi_l instead of eta c_l^2 dS/dPhi_l
  (c_l = tr Phi_l / P). For a Gaussian layer the tilt follows the kernel as dPhi_hat = -Phi^-1 dPhi Phi^-1, so this is
  the Newton direction for Phi_hat(Phi) = T at fixed T (eta = 2 a full Newton step; a test checks it), and the two scales
  coincide exactly when Phi_l = c_l I (a test checks that too). The trace scale was far too small along the top
  eigenvectors of a low-rank kernel (the exemplar's tanh kernel: eigenvalues 4.4 and 2.1, the rest below 0.07,
  c^2 = 0.1). `eta_max`, which caps only the outer step size (`eta_max_phihat` caps the inner one), defaults to 0.25: a
  bounded phi responds to the tilt several times more weakly than a Gaussian (0.3 of it at the exemplar's kernel,
  measured), so its Newton step is near eta = 0.6, and at eta = 1 the exemplar's kernel wandered by up to 13 %.
- Last-layer start (`inner_start="target"`): every inner ascent of the last layer restarts at T = Pi(-2c A Y Y^T A),
  its Stein target at the current Phi_L (exact, a function of Phi_L only; Pi the tilt projection, whose change enters
  `tilt_projected_rel`). The inner residual pins Phi_hat_L only along directions the kernel responds to; along the
  others every inner step adds Monte Carlo noise that nothing removes, and continued across outer steps it grew the
  exemplar's ||Phi_hat_L|| from 0.44 to 0.8-1.4 against a fixed point of 0.41 (Frobenius fixed-point residual 1 to 3)
  while Phi itself sat within 2 to 4 % of an independent reference. Restarted at T it cannot pile up. What the iteration
  then is: steps are validated at the next run, so the ascent always ends with at least one step past its last
  measurement, and the outer gradient run sees Phi_hat_L = T + D, D the inner steps from T; on most outer steps the
  residual at T is already below tolerance and D is the single step eta_hat (<psi psi^T>_T - Phi_L) / (2 c^2). The outer
  step (eta / 2) Phi_L D Phi_L is then a damped stochastic Picard step of Phi_L towards <psi psi^T> under T (for a
  Gaussian layer, Phi <- Phi + (eta eta_hat / 4) (<psi psi^T>_T - Phi) up to the c^2 factor). So the recorded
  fixed-point residual ||Phi_hat_L - T|| / ||T|| of the last layer measures D and scales with eta_hat: it is not that
  layer's convergence measure. `history["picard_resid"]` is: ||<psi psi^T>_T - Phi_L|| / ||Phi_L||, the inner
  residual of the ascent's first run (the log prints it as `picard=`, the solver-health figure and the exemplar's
  summary show it). Near convergence it matches the exact value to its Monte Carlo error; after a large move of T it
  reads low for a step or two, because the chains, equilibrated under the previous tilt, lag the restart (the
  weak-response test measures both). Hidden layers continue from their previous tilt (their target is itself a Monte
  Carlo estimate). Not solved by any of this: a bounded phi at L >= 2. The exemplar at L = 2 ends in
  `UnconvergedSolveError` under the legacy and the new control alike; the hidden layer's Stein target
  sym(<u h^T>_{l+1} Phi_l^-1) inverts a nearly rank-two kernel (eigenvalues floored only at inv_floor_rel x lambda_max),
  and its fixed-point residual is about 1200 already at the net's kernels.
- What it costs a Gaussian layer: with eta capped at 0.25 the L = 1 linear test problem approaches its analytic saddle
  more slowly than with the legacy control (distance 0.054 after 10 outer steps against 0.019) and ends as close (0.015
  against 0.013 after 40; `tests/test_meanfield_step_control.py` pins a lag below 0.1 at every step and the end points
  within 0.01). A weak-response tanh layer with a quadrature reference (same file) ends 0.042 to 0.046 from it after 30
  outer steps (five seeds), where the legacy control stays 0.110 to 0.119 away.
- Outer-run health guard (`max_h2_prior_ratio`, `meanfield._outer_run`): a step is validated by the run after it, so
  every inner ascent ends with a step it never measured, and the outer-gradient run is the first run at that tilt. That
  run is held to the step validation (`_healthy`: h^2 growth and the absolute bound, HMC
  divergences / resets / step-size collapse, importance ESS drop, MC-error jump); when it
  fails, the trailing step is reverted (tilt and chain state) and
  retaken at half the step size, up to max_backtrack times. Under inner_step_control="progress" halving stops at
  eta_min_rel x eta_phihat; a step that still fails there is dropped (back to the validated point before it). A run
  that fails with nothing left to try (after max_backtrack retries, at that validated point, or with no trailing step)
  raises `UnhealthySolveError`, whose message names the checks that failed with their values and the tilt the failing
  run was at (the retaken step, the validated point, or the ascent's last point). Retries and drops are recorded per
  layer in `history["n_retry_outer_run"]` and `history["outer_run_dropped"]` and logged as a WARNING line; the inner
  loop's own reverts stay in `n_backtrack_inner`, and `tilt_projected_rel` keeps the projection change of a dropped
  step (it was an inner step of that outer step). (An importance test with eta_phihat 1e4 reaches the floor: its
  trailing step collapses the ESS at every size down to it.) The message's hint on escaped
  chains is added only when an h^2 check failed.
  Why the outer run: on the exemplar's relu problem with eta_max = 0.1 (see "The relu tilt
  rule" above) the inner loop of outer step 5 had converged and its trailing step went to a tilt that is not
  normalisable; an unchecked outer-gradient run samples it at h^2/prior 2977, and its gradients drive the residual
  from 1.3 to 92 (the replay with `max_h2_prior_ratio` and the outer check absent). Progress-based inner acceptance cannot see this: the inner rule never sees that run. Why an absolute
  bound: max_h2_growth bounds only the jump from the accepted point before, so a scale that climbs in steps of less than
  10x, or a run that starts escaped, passes it. Legitimate h^2/prior: 1.3 (tanh exemplar, every run of its HMC and
  importance solves), up to about 3 (relu near-misses), 5.6 (L = 2 tanh); escaped chains 3e3. The bound at 100 never
  binds on the tanh exemplar at its defaults (both samplers, measured: largest h^2/prior 1.33 over every run checked,
  no retries), the analytic Gaussian saddle tests or the weak-response tanh test (all three assert it; largest
  outer-run h^2/prior 1.1 to 1.3).
- Monte Carlo error (`max_mc_err_growth`, `meanfield._health_failures`): a run validating a step, an
  inner run or the outer-gradient run, is unhealthy when its relative MC error of <psi psi^T> per
  transition (MC error x sqrt(transitions)) exceeds max_mc_err_growth (10) times that of the
  accepted point before the step. Relative, like the ESS-drop rule: the size of the MC error is a
  property of the sample size (chains, transitions) and of the point, which no revert of a step
  cures; only a rise blames the step (its chains mix worse there, n_eff = draws x ESS fraction). Per
  transition: at a fixed point the MC error falls as 1/sqrt(transitions), and the outer-gradient run
  is longer than the inner runs it is compared with. The rule is a backstop: a ratio of 10 is about
  a hundredfold ESS drop under HMC, where the h2, divergence and step-size checks normally fire
  first, and under importance sampling it overlaps min_ess_drop. Why 10, not the 3.2 of a tenfold
  one like min_ess_drop: the MC error is itself an estimate (from fourth moments and the lag-1 ESS
  estimate), and on the exemplar's relu problem at the default step control (40 outer steps, growth
  unbounded) the runs sound in every other way rose up to 6.3x over the accepted point before (99th
  percentile 3.2, 9 of 579 above 3); at 3 a sound step is reverted that often, and a lucky-low
  reference can keep rejecting at the step-size floor until the inner give-up raises. On the eta_max
  = 0.1 relu replay (below) a bound of 3 also rejects steps at outer step 2 on the MC error alone
  (five of its nine reverts), which changes the trajectory; at 10 it is that of the code before. The
  first run of each inner ascent has no step to judge; the warm-up and an outer step's probe runs
  collect no moments, so a solve's first point has no reference. Nor is there one at an MC error of
  0 (<psi psi^T> = 0: a relu layer off in every chain, from which any growth is infinite), or at a
  non-finite one, which is logged as a WARNING at the end of the outer step. The absolute bound it
  replaces, max_mc_err = 1, rejected every inner step of a solve with few chains: the pinned
  32-chain solves (`tests/fixtures/hmc_solve_*.pt`) sit at MC error 1.75 to 5.3 in every run; they
  accepted no inner step, and their eta_phihat halved 0.05 -> 0.0125 -> 0.0031 -> 0.00078 over three
  outer steps. They now accept two inner steps per layer and outer step (fixtures regenerated; the
  `_legacy_steps` ones, whose inner ascents end before a checked step, are bit for bit unchanged).
  Noise of the ratio, per transition, measured: up to 1.66 in the 32-chain solves; 1.31 (HMC) and
  1.15 (importance) on the tanh exemplar at its defaults, which the rule leaves bit for bit
  unchanged (both samplers, 80 outer steps). Hash: max_mc_err_growth enters only off 10, and
  max_mc_err stays in it at 1 (`fct.config.RETIRED_SOLVER_FIELDS`), so no hash moves; a cached solve
  whose inner steps max_mc_err rejected (MC error above 1: few chains) keeps its hash but is not
  what the solver now gives (the hash-scope note at `fct.config.HEALTH_BOUND_DEFAULTS`).
- Inner give-up: an inner step that keeps breaking the sampler is reverted and retaken at half
  size (not below the floor under "progress") up to max_backtrack times since the layer's
  last accepted point; the next failure raises `UnhealthySolveError`. Counted per step, not
  per inner index: the ascent runs each layer once per index, so a budget of
  max_backtrack x (index + 1) was never spent, and the ascent ran on to n_inner_max.

History values are stored per outer step; arrays become lists for saving. The
history keys are those of the notebook's `keys` list plus `is_max_weight`, `picard_resid` (a scalar: the last
layer's residual at its Stein target, NaN unless `inner_start="target"`; see Step control), `n_accepted_inner` / `n_rejected_inner` (per
layer, the inner steps of that outer step accepted, and reverted because the residual rose; `n_backtrack_inner` counts
those reverted for sampler health), `n_retry_outer_run` / `outer_run_dropped` (per layer, the unsound outer-gradient
runs before the accepted one, and whether the inner ascent's trailing step was dropped; see "Outer-run health guard")
and `tilt_projected_rel` (per layer, the largest
relative change ||Pi(x) - x|| / ||x|| the tilt projection made to an inner step of that outer step, or to the last layer's
start; 0 without projection)
(`meanfield.HISTORY_KEYS`),
except that `align_net` / `dist_net` are omitted when `solve` is given no net (instead of
lists of `None`). Both samplers fill every key: under importance sampling `hmc_ess_frac` is the Kish ESS fraction,
`hmc_mc_err`, `hmc_stein_mismatch`, `hmc_h2_ratio` keep their meaning, and `hmc_accept`, `hmc_eps`, `hmc_div`,
`hmc_reset`, `hmc_max_abs_dH`, `hmc_rho1` are NaN; under HMC `is_max_weight` (largest importance weight share) is NaN.

## linear_meanfield.py with spatial kernels (the spectral LinearProblem)

The exact linear solve for a spatially embedded network: hidden layer l's weights have the prior K_l (x) K_{l-1}, the
input layer K_1 (x) K_in, the readout K_out (x) K_L, with any symmetric PSD K_l (N x N), K_in and K_out. Pure
computation; `fct.spatial_meanfield` builds its inputs from a config and `fct.meanfield` solves them (see "The spatial
solve from a config" below; docs/issues/spatial-linear-meanfield-program.md). The
equations (a_K), (b_K), (c_K) are in the module docstring and latex/notes/linear_meanfield_iteration.tex.

```python
@dataclass(frozen=True)
class Spectrum: values (k,); weights (k,)     # the distinct positive eigenvalues of one K_l, weights multiplicity / N
    @classmethod of(eigenvalues) -> Spectrum  # from all N eigenvalues; exact ties grouped; |lam| <= SPECTRUM_RTOL (1e-12)
        # * max is a zero (dropped, still counted in N); more negative, NaN or none positive: ValueError
@dataclass(frozen=True)
class OutputKernel: eigvals (D_out,); eigvecs (D_out, D_out)   # K_out = U diag(mu) U^T; .of(K_out) checks symmetric PSD
@dataclass(frozen=True)
class SpatialKernels: hidden: tuple[Spectrum, ...]  (one per hidden layer); output: OutputKernel
def input_kernel(X, K_in=None) -> Tensor      # Phi0 = C_0 = X K_in X^T / D_in; K_in enters nowhere else
LinearProblem(..., spatial: SpatialKernels | None = None)   # None: K_l = I, K_out = I, bit-for-bit the isotropic solve;
    # spectra must be on Phi0's device and dtype (ValueError)
def spatial_solution(prob, point) -> SpatialSolution   # C (L, P, P), Phi (L, P, P), V_r (P, r),
    # modes: tuple[ModeMoments(values, weights, blocks (k, r, r))]: mode k's second moment is V_r blocks[k] V_r^T
```

C vs Phi. With spatial kernels the order parameter the iteration solves for is the K-weighted kernel
C_l = (1/N) <phi^T K_l phi>: `solve_linear`'s `Point.Phi` is C, and the residual, error estimate and learned part are
measured on it. The plain kernel Phi_l = (1/N) <phi^T phi> (what an unweighted kernel of the trained net estimates) and
the per-mode moments come only from `spatial_solution`, which recomputes them at the solved tilts. Without spatial
kernels C = Phi.

Cost per sweep and layer: one eigh of Sigma_l, a Cholesky and its inverse batched over the k distinct eigenvalues on
r x r blocks (memory and time linear in k), one batched solve for (b_K), one eigh of C_L for (c_K). A spectrum spanning
many decades can defeat the default damping (eta = 1): the iteration raises LinearIterationError although a
normalisable saddle point exists, and a smaller linear_eta converges (pinned in tests/test_linear_spatial.py). That
failure is the non-normalisable window (below), which the back-off of the solve from a config retries.

```python
class IterationFailure(enum.Enum)   # LinearIterationError.reason: PRIOR_NOT_NORMALISABLE (Phi_hat = 0), DAMPING_FLOOR
    # (eta below eta_min on non-normalisable trial tilts), RESIDUAL_ROSE (eta below eta_min on a rising residual),
    # NOT_NORMALISABLE_WINDOW (MAX_INF_IN_WINDOW of the last INF_WINDOW sweeps), SWEEP_CAP, NON_FINITE_RESIDUAL;
    # ansatz_meanfield raises the same kinds. LinearIterationError(message, reason); Reference.reason when the Y = 0 solve failed
def saddle_margins(prob, point) -> np.ndarray   # (L,) min over modes of lambda_min(I + lambda S T S) at (Phi, G(Phi)), range block;
    # without spatial kernels the one mode lambda = 1; a diagnostic (<= 0: not normalisable)
```

def readout_predictor(prob, C_last) -> Tensor   # (P, D_out) the posterior mean of a readout of covariance K_out (x) C_L,
    # ridge alpha: output o of Y U_out is mu_o C_L A_o y_o, rotated back; without spatial kernels Phi_L (alpha I + Phi_L)^-1 Y

### The theory-only solve of an ensemble

The theory depends on no member and not on the ensemble size, but a solve with a net is tied to one network (its
history's `align_net`, `dist_net` and `train_mse_net`). So the exp solve stage solves an ensemble setting (net.B > 1,
`exp.is_theory_solve`) once, without a network: `run_theory_meanfield(cfg, dataset, dir)`, trained or not, and never
again when the members are trained (`_done_without_net` does not apply). Nonlinear and sampled settings are refused as
for one network (`require_exact_linear`), before anything is written. A setting whose solve reaches no saddle point
from the prior by the damping back-off is a result, recorded in meanfield/no_saddle.json (see "No saddle reached: a
recorded result"); any other
failed solve fails alone: `exp run` reports its `UnconvergedSolveError` (the failure's kind and the dampings tried) on
one line, goes on with the other settings and exits 1 listing the failed indices; the setting's solve stays "missing".

Cache key: `theory_hash(cfg) = meanfield_hash(cfg with net.B = 1)`. B enters the net section's hash when it is not 1
(`HASH_OMITTED_AT_DEFAULT`), so `meanfield_hash` of an ensemble would move when `exp extend` grows it; the key at B = 1
does not, and it is an existing key, so no hash moves. The other sections stay in it (train fields such as lr and the
seeds do not change the theory, but a key without them would be a new hash; each setting simply solves once). For
B = 1 the two keys are equal, so a single network's solve and its theory share meanfield/final.pt, and once such a
setting is extended its solve (with its net) is read as the theory. `exp status --stage solve` reports an ensemble's
theory solve as done or missing like any solve, and names the settings whose solve is the theory alone.

Readers: `load_theory_meanfield` (any B), and `ring_view.load_ring_theory(run)`, which offers it beside the predicted
law (`linear_theory.predicted_spectra`) and raises FileNotFoundError naming `exp run ROOT --index i --stage solve` when
the solve stage has not run, or NoSaddleError when the solve recorded that it reached no saddle point and wrote no
final.pt (`ring_view.no_saddle`; `theory_section` then says "no saddle reached from the prior by the damping
back-off in the mean-field solve (...)" instead of the solve advice). `ring_view.mean_field_spectra(run)` reads it as tuning-map spectra
(K x N, on the axes of `predicted_spectra`): the per-mode moments are not saved, so
`ring_meanfield.cached_theory_spectra` rebuilds them with `spatial_solution` at the saved point (C and the last
sweep's tilts) and refuses a cache whose rebuilt C or plain Phi misses the saved one by more than `REBUILD_RTOL`.

### The spatial solve from a config

`run_meanfield`, `config_linear_problem` and the exp solve stage solve a config with a `spatial` section when the net
is linear (net.phi = "id", linear_single_site "exact"; for an ensemble setting in exp, the theory alone, see "The
theory-only solve of an ensemble"). The inputs are
`spatial_meanfield.spatial_meanfield_inputs(cfg, dataset, n_points)` on the points solved (built on the CPU, moved to
the solve's device): Phi0 = X K_in X^T / D_in, the hidden spectra and the output kernel, all of the kernels the run
samples. `solve(..., spatial=inputs)` and `linear_problem(..., spatial=inputs)` take them as a keyword; the constants
are the isotropic ones (`network_constants`). `config_linear_problem` returns the spectral `LinearProblem` and the
config's iteration settings (no back-off: `solve_linear` of it gives C as Point.Phi).

```python
SolveResult(Phi, Phi_hat, history, samplers, spatial: SpatialRecord | None = None)
    # spatial solve: Phi is the PLAIN kernel (1/N)<phi^T phi> (what `net_kernels` estimates), Phi_hat the tilt conjugate to C
@dataclass(frozen=True)
class SpatialRecord: C (L, P, P); hidden: tuple[Spectrum, ...]; output_eigvals (D_out,); eta: float;
    reference_eta: float | None; learned_part_of = "C"; version = SPATIAL_MEANFIELD_VERSION
    # final.pt's "spatial" entry (to_payload / from_payload); per-mode blocks are not saved
def load_spatial_meanfield(cache_dir, cfg, device, allow_unhealthy=False, log=print) -> SpatialRecord   # load_meanfield's checks
def spatial_dampings(settings) -> list[float]   # linear_eta, linear_eta / 2, ..., / 2**SPATIAL_ETA_HALVINGS (4), none below eta_min
def backed_off(settings, attempt: Callable[[IterationSettings], T], log, what="exact linear solve") -> tuple[T, float]
    # attempt at each damping in turn; retried only on SPATIAL_RETRY_REASONS = {NOT_NORMALISABLE_WINDOW, DAMPING_FLOOR,
    # RESIDUAL_ROSE} (the non-normalisable and rising-residual failures a smaller start can cure), logged
    # "<what> failed at linear_eta=...; halving linear_eta"; any other failure, or the last damping's, re-raised with a
    # note "<reason>; tried linear_eta ..."
def spatial_reference(problem, settings, log) -> tuple[Reference, float | None]   # the Y = 0 solve backed off, and its damping
```

- What is saved: final.pt's "Phi" is the plain kernel, where an isotropic solve saves its Phi, so every reader that
  compares with the net (`load_meanfield`, the CLI's kernels figure, the history's align_net / dist_net) gets the
  quantity the net measures; "spatial" holds C, the spectra, mu and the dampings. C = Phi without spatial kernels.
- Readers: the history's exact_resid, exact_step, exact_error_estimate, exact_learned and exact_learned_resolved are
  of C (the iterated order parameter; the learned-part flag stays on C, `SpatialRecord.learned_part_of`); s_det is
  (gamma / 2 D_out) sum_o ln det(I + mu_o C_L / alpha) (`readout_determinant`, of C); train_mse_theory is that of
  `readout_predictor` at C_L (the readout sees K_out (x) C_L); align_net / dist_net compare the plain Phi with the
  net's kernels; the on_outer snapshot carries the plain Phi and G(Phi) (`OuterSnapshot.spatial` True, so
  `exemplar.live_figures` labels the tilt C-hat). `fct.ansatz_meanfield` (isotropic) refuses a
  spatial problem (`refuse_spatial`), and so does `linear_variants_view.solve_meanfield` through it.
- Damping back-off (`_solve_spatial`, `backed_off`): a data solve that fails with the non-normalisable window
  (NOT_NORMALISABLE_WINDOW, what a wide penalty spectrum gives at eta = 1 while a smaller eta converges) or stops at
  its damping floor (DAMPING_FLOOR, RESIDUAL_ROSE) is retried at the next of `spatial_dampings`; each retry is logged
  ("halving linear_eta"), the history is the converged attempt's (its exact_eta shows the damping), and
  UnconvergedSolveError names the failure's kind and the dampings tried. Not retried: the sweep cap (a smaller damping
  only converges more slowly), a prior that is not normalisable (independent of the damping) and a non-finite
  residual. Where the back-off reaches no saddle point from the prior (most real spatial presets,
  docs/issues/spatial-mf-wiring.md) the retries cost about 5 x 50 sweeps, seconds at their sizes. The Y = 0 reference backs off by the same rule (`spatial_reference`), warned about once if it fails.
  Deterministic, so the dampings used are recorded but not hashed. on_outer sees the sweeps of failed attempts too. The
  isotropic solve does not back off (bit-for-bit unchanged).
- Hash: `fct.config.SPATIAL_MEANFIELD_VERSION` (1) enters the meanfield hash only when `spatial` is set and the solve is
  exact linear (`is_exact_linear`: the sampled solver refuses the spatial prior), so a fix to the spatial solve can
  invalidate spatial solves alone; no other hash moved. final.pt of a spatial solve read without spatial kernels (or
  the reverse) is a StaleCacheError (`_check_spatial_matches`).
- `scripts/spatial_meanfield_table.py [--preset NAME ...] [--timeout S]` solves the phi = id settings of the spatial
  presets (all settings "as id" for a preset without one) at their real sizes through `config_linear_problem` and the
  back-off, one process per setting killed after S seconds (600), and prints a markdown table: outcome or failure
  kind, the damping used, sweeps, seconds and the smallest `saddle_margins` at the last accepted sweep. It solves in
  memory and does not read the no-saddle records of an experiment (below); `exp status --stage solve` lists those.

### No saddle reached: a recorded result

A spatial exact solve that fails at every one of the back-off's SPATIAL_ETA_HALVINGS + 1 dampings, its last attempt
having accepted at least one sweep, with one of `NO_SADDLE_REASONS` (= `SPATIAL_RETRY_REASONS`:
NOT_NORMALISABLE_WINDOW, DAMPING_FLOOR, RESIDUAL_ROSE) reached no saddle point from the prior by the damping back-off.
That is the solve's result, not an error to retry: `solve` raises `NoSaddleError` (an `UnconvergedSolveError`) and,
with a checkpoint_dir, writes `meanfield/no_saddle.json` where final.pt would be. The record claims no more than
that: it is not a proof that no saddle point exists (a warm start or a continuation may reach one), so it records how
the saddle was looked for, and a map of such settings can be qualified again when the solver changes. Still plain
`UnconvergedSolveError`, nothing recorded:
- the sweep cap (a slow iteration), a non-finite residual (a numerical fault), a prior that is not normalisable (a
  configuration error);
- a back-off cut short by linear_eta_min (fewer dampings tried: with linear_eta_min = 0.5 the six-decade problem stops
  at the floor at 1 and 0.5 although the full back-off converges), or one whose last damping is not above
  linear_eta_min (that attempt cannot halve its damping once, so the full back-off is only nominal);
- a last attempt that accepted no sweep (nothing reached to measure);
- any failure of the isotropic solve, which does not back off.

```python
# fct/no_saddle.py: the record's I/O and checks (no solve, no config)
NO_SADDLE_FILE = "no_saddle.json"
NO_SADDLE_OUTCOME = "no saddle reached from the prior by the damping back-off"
NO_SADDLE_REACH_VERSION = 1   # bump with any change to the iteration, the back-off or the start; not in any hash
START_COLD = "prior (cold)"
def read_record(path) -> dict          # ValueError if not such a record
def write_record(path, record) -> None # strict JSON (ValueError for NaN / inf, nothing written), .tmp + rename
def stale_reason(record, keys, wanted, check_reach=True) -> str | None; def outdated(record) -> bool
def current_record(path, keys, wanted) -> dict | None   # StaleCacheError for any record that does not stand for the solve
def summary(record) -> str             # "<KIND>; tried linear_eta 1, ..., 0.0625; min margin -31.6 after 50 sweeps"
def finite_margins(margins) -> (list[float | None], float | None)   # non-finite as None; min of the finite ones
def code_version() -> str | None       # `git rev-parse --short HEAD` (+ "-dirty" from `git status --porcelain
                                       # --untracked-files=no`), GIT_OPTIONAL_LOCKS=0 (no index.lock); None without git
# fct/meanfield.py
NO_SADDLE_REASONS = SPATIAL_RETRY_REASONS
class NoSaddleError(UnconvergedSolveError): record: dict    # pickles with its record
def no_saddle_path(cache_dir) -> Path; no_saddle_summary = no_saddle.summary
def no_saddle_state(cache_dir, cfg) -> "absent" | "current" | "outdated" | "stale"   # under theory_hash and cfg's record
def current_no_saddle(cache_dir, cfg) -> dict | None   # StaleCacheError for a record that is not current
# no_saddle.json:
#   outcome; kind (IterationFailure name); message; dampings (tried, in order); margins (per layer,
#   min_q lambda_min(I + lambda_q S T S) at the last accepted sweep of the last attempt, `lin.saddle_margins`; a
#   non-finite one as null); min_margin (the smallest finite one, or null); sweeps (accepted, last attempt);
#   config_hash (the solve's key: theory_hash, = meanfield_hash at B = 1); the record a final.pt carries
#   (action_version, n_points, gamma, the constants, readout_gain while the cfg leaves alpha or c to it);
#   reach_version; start ("prior (cold)"); solver (the EXACT_LINEAR_FIELDS of cfg.meanfield.solver: the sampler's
#   fields may be infinite, which strict JSON refuses);
#   spatial_version (SPATIAL_MEANFIELD_VERSION); code_version
```

- Cache: the record is keyed like a final.pt (the solve's config hash and record) and by the reach version. A changed
  config makes it stale (`exp status` "stale", with a note naming the file to delete; `run_setting` and the loaders
  StaleCacheError, `run_setting`'s naming the file). A record of another reach version is "stale" in the status
  (noted "of an older solver: exp run will solve it again") and for the loaders, and
  `run_setting` (and `solve`) solve the setting again, logged. Training the net or growing the ensemble does not make
  a record stale: the theory depends on neither.
- A later solve of the same key raises NoSaddleError from the record without solving; `retry_no_saddle=True`
  (`solve`, `run_meanfield`, `run_theory_meanfield`, `run_setting`; `--retry-no-saddle` on `fct solve` and
  `fct exp run --stage solve`, refused for the train stage; `FCT_RETRY_NO_SADDLE=1` for `jobs/fct_solve.sh`) solves
  again. A solve that starts removes the record, so it never outlives a retry that ends in another error.
- final.pt wins: the solve removes the record before it solves, so it never leaves one beside its final.pt; one
  there comes from older code, a hand-made file or a concurrent writer, and is ignored by the status, the loaders and
  the ring view, and removed by the solve's cached path.
- Loaders: without a final.pt, `load_meanfield`, `load_spatial_meanfield` and `load_theory_meanfield` raise
  NoSaddleError with the record (accepted under the loader's key or `theory_hash`) instead of FileNotFoundError.
- exp: `setting_status(..., "solve")` is "no-saddle" (`exp status` counts it apart: "..., N no-saddle"). `run_setting`
  logs one line, "setting i: no saddle reached from the prior by the damping back-off (<summary>); recorded in
  <path>", and returns True (False otherwise), so `exp run` (with or without --index) and `fct solve` exit 0 for it: it
  is a result. A recorded setting is skipped ("...; skipped (--retry-no-saddle solves it again)"). `exp run` without
  --index ends with "k of n settings: no saddle reached ...: [indices]" when there are such settings.

## ansatz_meanfield.py (the ansatz-restricted linear saddle point)

The action of `linear_meanfield` (readout gain and determinant term included) restricted to Phi_l = U diag(phi_l) U^T
and Phi_hat_l = U diag(h_l) U^T for one fixed orthonormal U, on the same `LinearProblem` (`meanfield.linear_problem` /
`config_linear_problem`, so the constants are the exact solve's by construction). The restricted gradient is the
diagonal in U of the general one, so the stationary point solves the per-mode equations of
latex/notes/linear_meanfield_iteration.tex (Section sec:modes) with x = diag(U^T Phi0 U), y = diag(U^T Y Y^T U):
(a_k) phi_l = sigma_l / (1 + t_l sigma_l), (b_k) h_l = s t_{l+1} / (1 + s phi_l t_{l+1}),
(c_k) h_L = -2c y / (alpha + phi_L)^2 + gamma / (alpha + phi_L), t = h + lambda_r, sigma_1 = s0 x, sigma_l = s phi_{l-1}.
They decouple mode by mode when U diagonalises Phi0 (the XX^T basis); in any other basis layer 1 is the diagonal of
the general site kernel on Phi0's range, phi_1 = diag(U^T Sigma_1 (I + T_1 Sigma_1)^-1 U), which couples the modes.
When XX^T and YY^T commute and U is a shared eigenbasis the ansatz is the general saddle point (the test).

```python
BASES = ("xx", "yy")              # eigenbasis of Phi0 = XX^T / D_in (the prior's), of YY^T
def eigenbasis(A, tiebreak) -> Tensor   # eigenvectors of A by descending eigenvalue; every degenerate span
    # (DEGENERATE_RTOL = 1e-10 of the largest) rotated to diagonalise `tiebreak` in it, so that commuting
    # matrices get a shared basis (eigh's basis of a degenerate span, e.g. a null space, is arbitrary)
def ansatz_basis(prob, name) -> Tensor  # "xx": eigenbasis(Phi0, YY^T); "yy": eigenbasis(YY^T, Phi0); ValueError otherwise
    # "yy" is a modelling choice beyond YY^T: its null span (rank YY^T <= D_out) is completed by Phi0's eigenvectors;
    # another rotation of it is another ansatz (Phi_L moved 27-29% on a random problem), immaterial when
    # range Y is inside range X (a linear teacher: both range Z)
def decouples(prob, U) -> bool          # U diagonalises Phi0 to DECOUPLED_RTOL = 1e-12 (relative Frobenius)
def mode_problem(prob, U) -> ModeProblem   # scalars, y, and layer 1's prior: per-mode sigma_1 (exact zeros off Phi0's
    # range, linear_meanfield.RANK_RTOL) when U decouples, else W = U^T V_r and Sigma_r = s0 diag(w) of the range basis
def mode_kernel(sigma, t); mode_inner_tilt(s, phi_l, t_next); mode_last_tilt(c, gamma, alpha, y, phi_L)   # (a_k), (b_k), (c_k)
def first_layer_kernel(mp, t1) -> Tensor   # (a_k), or diag(W S(I + S T_rr S)^-1 S W^T) via linear_meanfield.site_kernel
def kernels(mp, h); tilts(mp, phi); residual(mp, phi, h) -> (resid (L,), margin)   # the sweep's pieces, on (L, P)
    # non-normalisable points raise linear_meanfield.NotNormalisable (layer, margin: the smallest 1 + t sigma)
@dataclass(frozen=True)
class AnsatzResult: problem; U; phi (L, P); h (L, P) = G(phi); decoupled: bool; history: dict[str, list]
    # .Phi = U diag(phi_l) U^T, .Phi_hat, .n_sweeps; history per accepted sweep: resid (L,), eta, n_halved, error_estimate
def solve_ansatz(prob, U, settings: IterationSettings) -> AnsatzResult
    # the damped iteration of linear_meanfield._iterate on (phi, h), same rules (start h = 0, halve eta on a
    # non-normalisable point or a residual above tol and the window's largest, the infinite-residual guard), so it
    # takes the general iteration's path under linear_accel "none" where that stays diagonal and lands on its branch;
    # O(L P) per sweep. It is never accelerated (settings.accel and depth are not read). The accelerated general
    # solve stays diagonal too (its iterates are combinations of diagonal ones) but takes another path; where the
    # per-mode roots are unique, or both iterations reach the same branch, the solutions agree (tested).
    # ValueError for a basis that is not P x P orthonormal (ORTHONORMAL_ATOL = 1e-10); LinearIterationError as solve_linear
def predictor(prob, Phi_last) -> Tensor     # f = Phi_L (alpha I + Phi_L)^-1 Y; train_mse(prob, Phi_last) its mean square error
@dataclass(frozen=True)
class AnsatzDistance: kernel (L,); predictor; mse_general; mse_ansatz; of_learned (L,) | None; learned_resolved (L,) | None
def ansatz_distance(general (L, P, P), ansatz, prior=None, solver_error=0.0) -> AnsatzDistance
    # ||Phi_a - Phi_g|| / ||Phi_g|| per layer (Frobenius), the same of f, both train MSEs, and with the saddle point
    # without data (linear_meanfield.reference_saddle) ||Phi_a - Phi_g|| / ||Phi_g - Phi_prior||
    # (NaN, flagged by learned_resolved and a PriorToWorkingPrecisionWarning, where ||Phi_g - Phi_prior|| / ||Phi_g||
    # is at or below linear_meanfield.learned_floor(solver_error), solver_error the two solves' error estimates added)
def compare_bases(prob, settings, bases=BASES) -> Comparison   # general solve (+ its Y = 0 reference; prior None and
    # reference_failure set if that failed) and each basis; both general solves run accel "none", like the ansatz solve,
    # so that where the two agree the distance is round-off, not an Anderson solve's error
```

`scripts/ansatz_meanfield_table.py [--preset P] [--dtype D]` prints the distances on every setting of a preset as a
markdown table (config by `exp.setting_config`, data by `data.make_dataset`, no training, nothing written).

## analyse.py

Pure functions (no I/O, no plotting) and thin cached wrappers.

```python
@dataclass
class GridPredictions: half_width: float; n_grid: int; y_grid (p²,2); h_grid (p²,L,N); z_grid (p²,d); test_error (p,p); train_error (P,)
def grid_predictions(net, dataset, data_cfg, n_grid) -> GridPredictions   # half_width = data_cfg.var/2 as in notebook cell 13
@dataclass
class LayerPCA: explained_variance (L,k); components (L,k,p²); similarity (L,k,L,k)
def layer_pca(h_grid, phi, n_components) -> LayerPCA                      # notebook cell 15
def neuron_maps(h_grid, phi, layer, n_grid) -> Tensor (N, p, p)           # notebook cell 16
def kernel_scales(Phi) -> Tensor (L,)                                     # tr(Phi_l)/P
def get_grid_predictions(cache_dir, cfg, net, dataset) -> GridPredictions # cached: analysis/grid.pt
def get_layer_pca(cache_dir, cfg, grid: GridPredictions, phi) -> LayerPCA # cached: analysis/pca.pt

@dataclass
class ExampleOutputs: indices (n,); x (n,D_in); y_true (n,D_out); y_pred (n,D_out)      # all CPU
def pick_examples(P, n, seed) -> Tensor (n,)                  # seeded CPU randperm prefix; ValueError if n > P
def example_outputs(net, dataset, indices) -> ExampleOutputs  # net under no_grad on dataset.x[indices]; ValueError for out-of-range or non-integer indices
def decode_object_action(x, grid_size) -> (agent_rc (n,2) int, objects (n,G,G) bool)   # inverts object_action's x
def decode_what_where(x) -> image (n,9,9)                     # row-major micro-grid, pixel (3R+r, 3C+c)
def r_squared(y_true, y_pred) -> float                        # pooled: 1 - SS_res/SS_tot over all entries, SS_tot about the grand mean; ValueError if the targets are constant
def r_squared_per_output(y_true, y_pred) -> float             # each output column about its own mean, averaged uniformly (sklearn's default); ValueError if a column is constant
def split_what_where(y, n_motifs) -> (where (n,9), what (n,n_motifs))   # the one definition of the column split; ValueError on a wrong width
def prediction_report(task, y_true, y_pred, cfg: DataConfig) -> dict[str, float]
    # linear_teacher, position: {"r2_pooled", "r2_per_output"} (the notebook shows both);
    # object_action: {"exact_match" (pred > 0.5 equals the target row),
    #   "argmax_optimal" (the argmax of pred is a 1 of the target row; a tied maximum counts as NOT optimal, so a constant
    #   prediction does not score through argmax picking 'stay' first),
    #   "stay_rate" (fraction of samples whose only optimal action is stay, from y_true: what a constant 'stay' would get)};
    # what_where: {"where_accuracy", "what_accuracy"} (top-1 over the first 9 / last cfg.n_motifs outputs)
    # ValueError for a task not in data.TASKS, mismatched shapes or a wrong output count
```

## modularity.py

Pure (no I/O, no plotting), vectorised over neurons. Scores how modular a layer is for the
task factors: `I[n, k]` is the plug-in mutual information (nats) between neuron n's rate and
factor group k, `r[n] = max_k I / sum_k I`, and `MIR = (mean_n r - 1/K) / (1 - 1/K)`
(1: every neuron informative about one group; ~0: information spread evenly).

```python
rank_bins(values (P,N), n_bins) -> (P,N) int64        # equal-frequency per column from mid-ranks; ties share a bin
factor_labels(factor (P,), n_bins) -> (labels, C)     # int factors relabelled 0..C-1; float factors rank-binned
mutual_information(bins, n_bins, labels, n_labels) -> (N,)   # one flat bincount for all neurons
neuron_factor_information(rates (P,N), factors, groups=None, n_bins=10) -> FactorInformation(member_mi (N,M), group_mi (N,K), group_names, raw_mi (N,M), null_mi (N,M) | None)
preference(group_mi, tol=1e-12) -> (r, dead)
neuron_mir(r, K) -> (N,)   # per-neuron (r - 1/K)/(1 - 1/K); K = len(layer_mir(...).group_names); dead neuron -> 0
mir(r, K) -> float         # = neuron_mir(r, K).mean()
layer_mir(...) -> LayerMIR(mir, r, group_mi, n_dead, group_names)
network_mir(rates (P,L,N), ...) -> list[LayerMIR]     # rates are phi(H); the caller applies phi
layer_mir_report(rates (P,N), factors, groups=None, n_bins=10, n_shuffles=5, seed=0) -> LayerMIRReport(mir, mir_corrected, mir_chance, n_dead, n_dead_corrected)
                                                      # exactly the numbers of layer_mir (none / shuffle) and shuffled_mir, in one pass: one binning, one shuffle loop
shuffle_factors(factors, generator); shuffled_mir(rates, factors, groups=None, n_bins=10, seed=0, n_shuffles=1) -> float
```

Conventions: integer factors are categorical, floating ones continuous. A group's information
is the sum of its members' (the total the neuron carries about them; the information about
their joint configuration cannot be estimated by a plug-in estimator). `groups=None` makes
each factor its own group. Dead neurons (total information <= tol, e.g. constant firing) get
r = 1/K, so they add zero to the MIR numerator; `n_dead` reports them. The plug-in
estimator is biased upward and max/sum has a positive floor for unrelated neurons, so plot
`shuffled_mir` (factors jointly permuted across samples) next to every MIR curve.

Bias correction: `neuron_factor_information` / `layer_mir` / `network_mir` take
`bias_correction="none"|"shuffle"`, `n_shuffles=5`, `seed=0`. With "shuffle", each member
information (before the group sum) has its mean over `n_shuffles` joint label shuffles
subtracted and is clamped at 0; a group whose raw information, summed over its members, is not
above `NOISE_FACTOR` (2) times its summed null has all its members zeroed, and a neuron with
every member zeroed is dead (r = 1/K). The test is per group, the unit the preference is formed
on: a row total compares a neuron selective for one group with the bias of all K groups (at P = 64
with k = 4 continuous latents and 8 bins that zeroes every neuron), and a per-member test lets a
group of many binary members through whenever one passes by chance (noise neurons scored a
corrected MIR of 0.77 on object-action). Its cost: within a group the comparison is with the sum of
the members' biases, so a neuron selective for one of the 25 object bits survives only if its
excess information exceeds ~112/P nats (0.03 at the experiments' P = 4096; at P <= 512 every
object-selective neuron is zeroed, so small-P runs on object-action have no usable corrected MIR).
The raw MIR has a cardinality-dependent
floor: at P = 8192, 10 rate bins, noise neurons score ~0.89 with one 25-way plus two binary
factors and ~0.10 with three five-way factors; corrected, the five-way set and the grouped
object-action set are ~0, while binary singletons leave a floor of ~0.1 (one of them passes the
test by chance a few percent of the time). The caches key on the config, not on this rule, so a
cached corrected MIR may come from the earlier row rule. The notebook plots the raw MIR, the
corrected MIR and the `shuffled_mir` baseline.

Group edge cases: a factor in no group is ignored by the group sums and the MIR (its member
information is still reported, corrected against its own null); a factor in two groups counts in both; a
constant factor is accepted (zero information, but it still counts towards K, so datasets with
a constant action bit work). Inputs are validated loudly (NaN rates or factors, mismatched
lengths, bad dtypes, K < 2).

## draw.py

Every `plot_*` takes `ax: Axes | None = None`, creates its own figure only if
none is given, returns the `ax`. `fig_*` functions build multi-panel figures
from `plot_*` (a figure that is one plot, like `fig_mir_vs_ratio`, just wraps its `plot_*`) and return the `Figure`. Nothing calls `plt.show()`.

```python
plot_test_error(test_error, half_width, ax=None)      # notebook cell 13 left (LogNorm, jet)
plot_train_error(y, train_error, ax=None)             # notebook cell 13 right
fig_learning(grid: GridPredictions, y) -> Figure
plot_pca_variance(explained_variance_l, ax=None); plot_pca_similarity(sim_ij, vmax, ax=None)
fig_representation(pca: LayerPCA) -> Figure           # notebook cell 15 layout
plot_neuron_map(map2d, half_width, ax=None); fig_neuron_maps(maps, half_width, n_cols, title) -> Figure   # cell 16
plot_training_history(history, ax=None)               # mse / loss vs epoch, log y
fig_solver_history(history) -> Figure                 # the notebook's plot_history dashboard, plus ESS / weight-share panels;
                                                      # absent, all-None and all-NaN columns (the other sampler's diagnostics) get no panel; panels "backtracking" and
                                                      # "eigenvalues raised to the PD floor" (n_backtrack_inner/outer, n_pd_clamped) joined the dashboard with the live view; layers are labelled from 0 here
plot_example_trial(dataset, ax=None); fig_example(dataset, cfg) -> Figure   # independent of results: targets y scatter + x embedding of a few points
fig_solver_health(history); fig_sampler_health(history)   # the live view's two groups of solver_history panels, layers labelled from 1 like fig_layer_kernels (SOLVER_HEALTH_KEYS: residuals, outer step size,
                                                      # fixed-point residual, last layer at its Stein target (picard_resid), train MSE theory vs net, step sizes,
                                                      # backtracking, rejected inner steps (n_rejected_inner),
                                                      # PD clamping, normalisability margin, alignment; SAMPLER_HEALTH_KEYS: HMC acceptance /
                                                      # eps / divergences, ESS, importance max weight, MC error); panels the sampler does not record are omitted; ValueError if none are
fig_layer_kernels({name: (L,P,P) stack}, title="")    # one row per name (e.g. Φ, Φ̂), one column per layer, each panel its own colour scale
plot_kernel(Phi_l, ax=None, title=""); fig_kernels(Phi_theory, Phi_net, shared_scale=True) -> Figure   # theory vs net kernels per layer; shared_scale=False gives each panel its own colour scale

# Result figures. `history` is the train.py history extended by the monitor with the keys below.
plot_loss_curves(history, ax=None)                    # total loss (solid) and the RAW logged mse (dashed), weight_l2 (dotted), rate_l2 (dash-dot) vs epoch, log y;
                                                      # the raw terms are not the weighted terms of the loss, so they do not add up to it; an all-zero series is labelled "(zero)"
                                                      # the legend sits outside the axis, to the right, so it never covers a curve
fig_loss_curves(history, title="") -> Figure          # plot_loss_curves as a full-width (FIG_WIDTH) titled figure
plot_training_history(history, ax=None)               # = plot_loss_curves
plot_mir_history(history, ax=None, which="raw", legend=True)   # one solid line per layer (LAYER_COLORS[layer]) vs monitor_epoch;
                                                      # which="raw": monitor_mir plus monitor_mir_chance dotted in the layer colour, y fixed to [-0.05, 1.05];
                                                      # "corrected": monitor_mir_corrected, same range (the corrected MIR is >= 0 up to round-off; the lower limit extends only if a value goes below -0.05)
plot_dead_neurons(history, ax=None, legend=True)      # monitor_n_dead_corrected per layer vs monitor_epoch
plot_neuron_tuning(curves, neuron, mir, latent_names, ax=None); fig_tuning(curves, neuron_indices, mir_per_neuron, latent_names) -> Figure
                                                       # one panel per neuron, one curve per latent (LATENT_COLORS, not the layer colours), common rate axis
plot_mir_matrix(values (n_r,n_w), lambda_r_values, lambda_w_values, title, ax, vmin, vmax)   # phase diagram: origin="lower", log tick labels, NaN grey
fig_mir_matrix(lambda_r_values, lambda_w_values, mir_by_layer (L,n_r,n_w)) -> Figure         # one per layer, shared _mir_colour_range + colourbar
plot_mir_vs_ratio(records: Iterable[MirRecord], ax=None, legend=True); fig_mir_vs_ratio(records) -> Figure   # MIR vs lambda_r/lambda_w, log x, colour by layer
fig_mir_history(history, title="") -> Figure          # three panels sharing epoch: raw (+ baseline, legend), corrected, dead neurons
plot_prediction_scatter(y_true, y_pred, ax=None, r2=None)   # all entries, identity line; r2 (computed by the caller) shown in a legend below the axis as "R² on these examples"
plot_paired_bars(y_true, y_pred, labels, ax=None, threshold=None)   # true / predicted value per output; artists labelled, the caller makes the (figure-level) legend
plot_object_grid(agent_rc, objects, ax=None)          # one scene: squares = objects, ring+dot = agent (visible on an object); row 0 at the top (up = toward row 0); ValueError unless objects is (G,G) and the agent is inside
plot_motif_image(image, ax=None, n_macro=3, motif_size=3)   # (n_macro*motif_size)² image with the macro grid at motif_size*k - 0.5
plot_example_outputs(task, outputs: ExampleOutputs, ax=None, r2=None) -> Axes   # NOT task specific: predicted vs true scatter of all entries (task only validated)
fig_example_outputs(task, outputs, data_cfg, n_show=None) -> Figure
    # linear_teacher (4 examples: ONE axis per example, shared x = output index and shared y, true as a hollow ring on a stem and
    # predicted as a filled diamond at the same x, one figure-level legend, + scatter of all entries), object_action (6: scene + paired action bars with a 0.5 line),
    # what_where (4: image + where / what bars, titled with the argmax decisions), position (scatter), each with one figure-level legend;
    # R² on the shown outputs is computed here via analyse.r_squared (omitted if the targets are constant).
    # ValueError: task not in data.TASKS, data_cfg.task != task, empty outputs, n_show < 1, or outputs inconsistent with data_cfg
    # (grid size, n_motifs)
```

History keys. `train.py` records `epoch`, `mse`, `weight_l2`, `rate_l2`, `loss` (lists of floats; an ensemble's carry a
member axis, which `train.member_history` removes before plotting). The monitor adds
`monitor_epoch` (list[int]) and `monitor_mir`, `monitor_mir_corrected`, `monitor_mir_chance`, `monitor_n_dead`,
`monitor_n_dead_corrected`: lists over monitor calls of lists over layers. The result plot functions raise
`ValueError` for a missing key (the message names it), an empty history, columns of different length, or a
different number of layers in different monitor calls.

## exp.py

An experiment is a batch of runs over varied `Config` fields, in one place so SLURM array jobs and local checks share a code path. The shared
settings (sizes, optimiser, monitor, seeds, task parameters) are the base `Config`; `axes` lists the hyperparameters that vary. Layout under a
experiment `ROOT`:

```
ROOT/exp.json                          # ExpConfig, written by `exp init`
ROOT/<task>/s{index:04d}_<label>/        # experiments with axes: one normal fct cache dir per setting, e.g. linear_teacher/s0001_L1_phitanh_rate_lambda1e-06_weight_lambda0.001
ROOT/<task>/s.../setting.json            # {"index": 7, "exp_hash": "...", "axes": {"net.L": 2, ...}}, written by run_setting beside config.json (a large_data experiment adds a "large_data" record)
ROOT/<task>/L{L}_{phi}_r{rate}/          # exp.json without `axes` (the modularity experiment): the original names, e.g. what_where/L3_relu_r0.001
```

The index makes a directory name unique (`:g` would print two close floats alike); the label (the last part of each axis path
and its value, characters outside letters, digits and `._+-` replaced by `-`) is for people. The index is zero-padded to
`INDEX_WIDTH = 4` digits so names sort in index order; `expand` refuses an experiment of more than 10**4 settings. `setting.json` lets a
notebook find a setting from its axis values (`find_setting_dir`) without recomputing the axes.

```python
EXP_TASKS = ("linear_teacher", "object_action", "what_where"); LAYERS = (1, 3, 5); PHIS = ("tanh", "relu"); RATE_LAMBDAS = (0.0, 1e-3)
MODULARITY_EXP_AXES = {"data.task": EXP_TASKS, "net.L": LAYERS, "net.phi": PHIS, "train.rate_lambda": RATE_LAMBDAS}   # used when exp.json has no axes
@dataclass(frozen=True) class Setting: index: int; axes: dict[axis, value] (axis order); task: str; relpath: Path
    # consumers read axes explicitly, e.g. setting.axes["net.L"]
MODULARITY_AXES = ("net.L", "net.phi", "train.rate_lambda"); EXP_OWNED_AXES: dict[axis, the experiment field to change instead]
class ExpConfig(StrictModel)   # description: str | None = None (what the experiment is; documentation only: in no hash, directory name, setting.json record or same_experiment check; omitted from exp.json when None), N, P (optional only under large_data, see below), n_epochs, lr (intensive under SGLD: the step is N lr; an SGLD experiment also states sgld_step_version = 2, see "Migrating SGLD experiments"), log_int, save_int, monitor_int (>=0; 0 runs no monitor, for an experiment read from its weights alone such as the toy presets, whose one-sector spectrum the MIR refuses; refused for the modularity experiment, axes = null, and the MIR readers report, lrtune refuse an unmonitored experiment through require_mir_monitor), monitor_bins, monitor_shuffles, monitor_kind = "mir" (TrainConfig.monitor_kind of every setting; omitted from exp.json at "mir"; "spectrum" is rejected at load unless every setting is linear_teacher with latents latent_basis accepts, checked by building each distinct dataset and calling latent_basis),
                             # linear_teacher: LinearTeacherParams(n_features, n_latents, latent_min, latent_max (each a float or one float per latent), teacher = "gaussian", orthonormal_scale = "unit", center = False), object_action: ObjectActionParams(grid_size, max_objects),
                             # what_where: WhatWhereParams(n_motifs), toy: ToyParams(sector_dims, sector_radii, D_out) = DataConfig's toy defaults (written to data.toy_*; omitted from exp.json at the defaults; a toy setting's D_in is recomputed from its own sector dims, so a linked data.toy_sector_dims+data.toy_sector_radii axis works), seeds: Seeds(data, net, train) = 0, dtype = "float32", device = "auto",
                             # task = "linear_teacher" (the base task, used unless data.task is an axis; any of DATA_TASKS = EXP_TASKS + ("toy",)), meanfield: MeanFieldConfig = MeanFieldConfig(), axes: dict[str, list] | None = None
    # base_B: int | None = None: the B before the first `exp extend`, recorded by it and never changed after (at most B, equal once an extension is backed out by setting B back; refused beside a net.B axis and by `exp init --set`; compared by same_experiment); omitted from exp.json while None, in no hash; read by fct.ring_view for the accuracy budget
    # Shared network and loss fields (library defaults, so an experiment without them builds the configs it always did): L, g, phi, B, init, weight_lambda,
    # rate_lambda, bias, bias_var, batch_size (online learning; omitted from exp.json at None, and with it set the built-in axes' combinations are validated at load), optimizer, beta; an axis of the same name wins (init is shared so that `--set init=prior` makes a whitened axis value valid
    # against the base, which every axis value is checked against alone). spatial: SpatialConfig | None = None, the spatial weight prior of every setting
    # (written to Config.spatial; training hashes change with it, exp_hash does not). A `spatial.<path>` axis varies a field of the section and
    # is rejected at load ("set the experiment's spatial section first") when the experiment has none; `spatial` itself is a valid axis only while the
    # section is None (its values are whole dumps, or None). A dict- or list-valued axis value (or one whose text exceeds MAX_LABEL_VALUE = 24 characters) is labelled in directory names as `<axis>-<6 hex of the
    # sha256 of its sorted JSON>`, so names stay short; the solve stage solves a spatial setting of a linear net with its spatial kernels
    # meanfield: the problem fields plus the `solver` group, library defaults (constants None: follow the network). It reaches every setting's
    # Config.meanfield but never enters a training hash or a directory name, so an exp.json without it (legacy) loads with the defaults and keeps both;
    # its n_points must not exceed P, checked when a setting is solved (ExpError), not at load, so a train-only experiment with a small P still loads;
    # it is read by the solve stage only (a meanfield.* path is also valid as an axis, as any Config field)
    # large_data: LargeData(nu, alpha) | None = None, the large-data limit P, N, D -> infinity at fixed nu = P/N and alpha = P/D (K fixed). Each
    # setting derives data.P = round(nu N) and data.D_in = round(P / alpha) (each the nearest integer, ties to even: Python round, 2.5 -> 2, 3.5 -> 4) from ITS OWN net.N (`large_data_sizes`; the net.N axis value, else the base N),
    # so N is the axis and nu, alpha, K, the latent bounds, the teacher, weight_lambda, beta, lr, phi, L and B are shared. P and linear_teacher.n_features
    # are then optional and omitted from exp.json (they are required, and refused as None, without large_data); an explicit value is accepted
    # only where it equals the derived one at every N the experiment runs. Refused at load, naming the field: axes = null (the built-in modularity axes vary data.task), a task other than linear_teacher (the base
    # task or a data.task axis), an axis on data.P or data.D_in, a P or n_features that disagrees. The derived sizes are in each setting's config.json
    # as plain data.P and data.D_in, and setting.json gains {"large_data": {"nu", "alpha", "P", "D", "P_over_N", "P_over_D"}}: the realised ratios, which
    # differ from nu and alpha by the rounding, are what to plot against. An exp.json without the block keeps every hash and directory name (the
    # block is omitted from exp.json at None, and exp_hash covers only the axes).
    # axes: axis = dotted Config path (net.L, net.phi, train.rate_lambda, train.weight_lambda, data.task, ...), values = explicit lists; an axis
    # overrides the base value (net.N over N, train.lr over lr, ...), except the fields the experiment owns, which are rejected: data.P, data.D_in,
    # data.seed, net.seed, train.seed, train.log_int, train.save_int, train.monitor_int, train.monitor_bins, train.monitor_shuffles, train.monitor_kind (change the
    # experiment field instead). At load every axis is checked alone (a Config field, not a section; non-empty; each value valid; no two values
    # build the same Config, so [0, 0.0] is a repeat), then every combination is built into a Config, so a bad axis name or value fails
    # naming the axis. data.task picks that task's parameters and D_in; weight_lambda is the experiment's `weight_lambda` field (the TrainConfig default 2e-4 unless set) unless it is an axis
# Presets: base experiments stored as data. fct/presets/<name>.json, one complete ExpConfig per file (no inheritance, no comments), is the only
# definition of a preset; its `description` carries the prose and caveats, so read the file rather than a copy here. The names are tiny, full,
# modularity (the same as full, two files: both names are in use), lambda_exp (the two lambda axes are 7 log-spaced values, one per decade, np.logspace(-6, 0, 7)),
# spatial_tiny, spatial_n_scan, spatial_exp, phase_transition, linear_ring, linear_ring_tiny (see "The linear-ring presets" below), large_data_tiny and large_data (the `large_data` block above; large_data_tiny runs in seconds on a CPU), linear_variants_finite, linear_variants_extensive and their `_tiny` twins (see "The linear-variants presets" below), and toy and toy_tiny (toy.tex's model: three latent spectra x three linked activation settings, SGLD with online learning, no monitor; the values and caveats are in the files' descriptions, the tuning behind them in docs/results/toy_tuning_2026-12.md). To change a preset edit its file; to add one, add `<name>.json` with name matching
# [A-Za-z_][A-Za-z0-9_]*. Files are read at call time, so a new file is seen at once with an editable install; a wheel holds the files it was built with.
def preset(name, directory=None) -> ExpConfig    # the base experiment <directory or fct/presets>/<name>.json, read through importlib.resources (so also from inside a wheel) and validated; PresetError (an ExpError, so a ValueError) naming the full path if the name is unknown (the message lists the presets and the ignored files) or the file is unreadable or invalid
def preset_names(directory=None) -> list[str]     # sorted, found at call time: regular files `<stem>.json` with stem matching [A-Za-z_][A-Za-z0-9_]*; folders (even `x.json`), dotfiles, a bare `.json`, README and other files are ignored; `*.json` files whose stem breaks the rule are reported by the unknown-preset error
def save_exp(exp, root) / load_exp(root) -> ExpConfig   # ROOT/exp.json (UTF-8; every writer goes through write_exp_text, which writes a .tmp sibling and renames it; exp_text(exp) leaves out every field of EXP_JSON_OMITTED_AT_DEFAULT at its default ("Fields added after artefacts existed")); load raises FileNotFoundError naming the path
def same_experiment(a, b) -> bool                      # every field equal except `description` (model_dump(exclude={"description"})); used wherever two experiments are compared (lrtune's trial root, migrate's resume check)
def expand(exp) -> list[Setting]                       # itertools.product over the axes in the order written (first axis slowest); index i is stable for a given exp.json and independent of the sizes; adding a value to any axis but the first renumbers later settings and orphans their directories (grow an experiment in a fresh ROOT)
def get_setting(exp, index) -> Setting                 # ExpError (a ValueError) "index i is out of range; valid indices are 0..N-1"
def setting_dir(root, setting) -> Path                   # ROOT / setting.relpath (see Layout)
def data_config(exp, task) -> DataConfig               # D_in from data.task_dims (2*G*G, 81, or n_features), never repeated in the experiment
def setting_config(exp, setting) -> Config             # base config for the setting's task (net seed = seeds.net, monitor_* from the experiment) with each axis value written over it
def setting_status(root, exp, setting, stage="train") -> "done" | "partial" | "missing" | "stale" | "unhealthy" | "malformed" | "no-saddle"   # (the last three for the solve stage only; no-saddle: a current meanfield/no_saddle.json without a final.pt, "No saddle reached: a recorded result"; a record of another config or reach version is stale) stage "train": done = train/final.pt exists with the config hash of this setting (data, net, train, loss version; only the hash is read); stage "solve": the same for meanfield/final.pt and the hash of data, net, train, meanfield (what run_meanfield writes; for an ensemble, net.B > 1, `theory_hash`, the hash at net.B = 1, and a trained ensemble never makes it stale); stale = a final.pt with another hash, or an unreadable one; partial = a ckpt_*.pt but no final.pt, or (train) a final.pt of fewer members than net.B written under this config with that smaller B (an extended experiment; "Growing an ensemble"); done (train) also needs net.B members, and a final.pt of more is stale; missing otherwise (so also a run that has not yet reached its first checkpoint). The stages are independent: a solve is stale when the solver or the training config changed, a trained net never when only the solver did
def exp_hash(exp) -> str                               # short hash of the built values of every axis (so [0, 1e-3] == [0.0, 1e-3]) plus the base task unless data.task is an axis; stored in setting.json
def read_setting(directory, exp) -> {"index", "exp_hash", "axes"}   # a setting directory's setting.json; ExpError naming the directory if it was written under another experiment or has no exp hash
def built_values(exp) -> {axis: [values as the built Config holds them]}   # used by exp_hash and the directory labels, so a value has one spelling in both
def find_setting_dir(root, exp, values) -> Path         # the one run setting of `exp` whose axes equal `values` (same_value: numbers to 1e-9 relative, also in lists; a bool equals only a bool;
                                                          # a subset of the axes is enough if unambiguous); only the experiment's own directories are considered; LookupError if none, several, or an unknown axis
def setting_members(root, exp, setting) -> int | None   # members of train/final.pt (1 for a single network); None without a readable one
def extend_experiment(root, by) -> ExpConfig            # rewrite exp.json with B + by (and, on the first extension only, base_B = the B before it) and return it; trains nothing (run_setting does); ExpError, exp.json unchanged, for by < 1, a net.B axis, or any partial setting (train)
def has_settings(root) -> bool                            # ROOT already holds a setting directory; `exp init` refuses to write a new exp.json there without --force
def run_setting(exp, index, root, log=print, stage="train", retry_no_saddle=False) -> bool   # True: no saddle reached
    # first validates/writes config.json and setting.json (ExpError if an existing one differs in data, net, train or the like: the experiment changed
    # under existing artefacts; this check comes BEFORE the done check, so a changed experiment raises even for a done setting; only the meanfield section
    # and net.B may differ (net.B as "Growing an ensemble" says), and config.json is then updated to the experiment's, so `python -m fct solve DIR` solves what the experiment does),
    # StaleCacheError if the stage's final.pt is stale, returns at once if done (log "already done (<stage>)"), else get_dataset and
    #   stage "train" (`_train_setting`): train_from_config(cfg, dataset, dir, log, monitor=make_monitor(dataset, cfg)), the monitor of train.monitor_kind, built (and so failing on unsuitable data) before training; resumes a partial run exactly (see train.py);
    #     a partial setting WITH a final.pt (fewer members than net.B: the experiment was extended) runs extend_trained instead ("Growing an ensemble");
    #     ExpError, before anything is written, for a final.pt of more members than net.B; a done train setting has any leftover staging directory removed (logged)
    #   stage "solve", ensemble (net.B > 1): run_theory_meanfield(cfg, dataset, dir, log), once, trained or not ("The theory-only solve of an ensemble");
    #   stage "solve", one network: run_meanfield(cfg, dataset, net, dir, log) into DIR/meanfield/, net = the trained net if train/final.pt exists (history gets the
    #     net-comparison keys), else None (keys absent; "no trained net" is logged). Resumes from a solver checkpoint; the net-or-not choice is fixed
    #     once a solve has started: a checkpoint written with the other choice raises ExpError (one line, naming the file; `exp run --index` prints it
    #     and exits 1), so train before solving, or delete meanfield/. A FINISHED solve that ran without the net is `stale` in the status once
    #     train/final.pt exists (its hash is unchanged; the stored net_Phi is None), and run_setting then deletes that final.pt and solves again
    #     with the net, so an experiment solved first and trained later ends up with the net comparison everywhere.
    #     config.json is rewritten (atomically, save_config writes a .tmp sibling and renames it) BEFORE the stale check, so even a stale solve's
    #     config.json already holds the experiment's current meanfield
    #     An InadequateSamplerError (importance sampling below the ESS floor) propagates and leaves no final.pt
    #   stage "solve", either: a NoSaddleError is logged in one line and returns True (it is recorded in
    #     meanfield/no_saddle.json); a "no-saddle" setting is skipped with a note unless retry_no_saddle; a
    #     record of another reach version is solved again; a stale record raises StaleCacheError naming the file
```

CLI: `python -m fct exp init ROOT --preset lambda_exp [--axis net.L=[1,2,3]] [--set N=64 --set n_epochs=2000 ...]`. With any `--set` or `--axis` the description becomes `Preset 'NAME' with overrides: --set a.b=1; --axis c.d=[...]` (each override as given, `--set`s first); without, the preset's description is kept. The format is written and read back by one pair in `fct/exp.py`, `derived_description` and `parse_derived_description` (-> `Overrides(preset, sets, axes)`, None for any other text). `--preset` lists the files of `fct/presets` in `--help`, read lazily so that a broken folder fails only `exp init`.
`--set` overrides a shared entry by dotted key; `--axis PATH=[values]` replaces or adds an axis (JSON list; the modularity presets have no editable axes and reject it); `--set axes...` is rejected (use `--axis`). `exp count|list|status|run --index i` all read the same `expand`, and `jobs/fct_exp.sh` takes the array size
from `exp count`. `exp status` and `exp run` take `--stage train|solve` (default train): train the nets or solve the
saddle points of the same initialised experiment, locally or as an array job (`jobs/fct_solve.sh`); `list` and `count` do not depend on the stage.
`exp migrate ROOT` (`fct/exp_migrate.py`, the only module that knows the legacy names) converts a folder that holds a legacy
`sweep.json`: it becomes `exp.json` (key `grid` renamed `axes`, null or absent kept; a file with both keys is a `MigrationError`, an
`ExpError` and so a ValueError) and every `setting.json` at the setting depth `SETTING_DIRS_GLOB` (never deeper, so a nested copy of an
experiment is left alone) gets `grid_hash` renamed `exp_hash`, value kept; hashes and artefacts are untouched. The rename is cosmetic, so it
keeps the old (in)consistency instead of judging it: a record left by an earlier experiment of the same folder (an `init --force` never
deletes settings) is renamed too and reported as "kept from an earlier experiment", with ", `exp run` refuses it, as before" when its
directory belongs to the current experiment under another hash. `plan_migration` reads and checks everything and writes nothing: the
converted file must validate as `ExpConfig` (a legacy file that does not, say one carrying the removed `meanfield.readout`, is refused
naming the field: the old code could not load it either, so the folder's results are stale under the current code; one whose
linear teacher spells `latent_range` is refused with both readings, [-a, a] and [0, a], and the hand edit to `latent_min` /
`latent_max` for each, since the file cannot tell which interval drew its latents), every
setting.json must be readable JSON with exactly one of the two hash keys, and a record with the experiment's own hash must have the
`index` and `axes` that the experiment gives its directory. `apply_plan` then converts the setting files, writes exp.json, and removes
sweep.json last, each file by `<name>.tmp` and `os.replace`; a failed write (an `OSError`) leaves a folder that running the command
again finishes. A folder with no setting files migrates. A sweep.json with no exp.json, or with an exp.json that is exactly its
conversion, is an interrupted run: running the command again finishes it (setting files already converted are accepted whatever their
`exp_hash`). It refuses, changing nothing, if exp.json exists without sweep.json ("already migrated"), if both exist and exp.json is not
the conversion, if sweep.json is missing, or if any file is inconsistent. Nothing else should run the old code on the folder meanwhile (a
checkout or SLURM job still on the old code would write `grid_hash` again). `load_exp` on a folder with sweep.json and no exp.json raises
`UnmigratedExpError` naming `exp migrate`, so every command that loads the experiment (and `exp init`) stops with that message.
A legacy sweep.json predates the SGLD step rule: an SGLD one is validated with `sgld_step_version` marked, its exp.json is
written unmarked (so it stays the old-rule file), and the command's last line says to run `exp migrate-lr ROOT` next.
Solver settings are `meanfield` in exp.json, set with `--set meanfield.n_points=50 --set meanfield.solver.n_outer=100 ...` at `exp init`. `lrtune.py` and `notebooks/build_modularity.py` are written for the modularity experiment (they read
`setting.axes["net.L"]`, `["net.phi"]`, `["train.rate_lambda"]`); `report.py` needs those three axes too (see below).

All settings share the seeds, so they differ only in the varied axes. The history of a finished setting has the `monitor_*` keys of
monitor.py. The monitor runs at epochs 0, k*monitor_int for every k with k*monitor_int < n_epochs, and n_epochs, so
when n_epochs is not a multiple of monitor_int the last two entries are closer than monitor_int (n_epochs=7, monitor_int=2: 0, 2, 4, 6, 7).

Size and style: the four figures read in the results notebook (`fig_loss_curves`, `fig_mir_history`, `fig_example_outputs`,
`fig_mir_heatmaps`) are built under `plt.rc_context(STYLE_RC)` (the `_styled` decorator), so they look the same wherever they
are called from (the CLI's `plot` figures are other functions and keep their own sizes). Fonts and line widths are centralised in
`draw.py`: `STYLE_RC` (font 14, axes title 16, labels 14, ticks 12, legend 13, figure title 18, line width 2.5, marker size 8,
axes line width 1.2), `LINE_WIDTH`, `MARKER_SIZE`, `ANNOTATION_SIZE` (heatmap cell numbers, 12) and the widths `FIG_WIDTH = 13` and
`HEATMAP_WIDTH = FIG_WIDTH + 1` inches. Function bodies take text sizes from the rc parameters rather than hard-coding them.
Heights stay in each `fig_*` and grow with the number of rows of panels. The legends of `plot_loss_curves` (right of the axis) and
`plot_prediction_scatter` (below it) assume such a constrained-layout figure and may clip in a caller-supplied `ax`. The notebook
sets `figure.dpi = 100` (about 1300 px wide; the executed notebook of the 36-setting experiment is ~14 MB and is not committed).

### The linear-variants presets

`linear_variants_finite` and `linear_variants_extensive` put three centred linear-teacher tasks on one axis: (i) an orthonormal teacher scaled by
sqrt(D/K) (`orthonormal_scale = "variance_matched"`) with isotropic latents on [-1, 1]; (ii) a Gaussian teacher (entries N(0, 1/K)), same latents;
(iii) as (i) with half-widths 1, 0.7, 0.4. All use `center = true`, `L = 1`, `phi = id`, no spatial prior, readout `sqrt_D_over_N`, float32, B = 8,
beta 15. The finite regime has P = 256 and D_in = D_out = 16 with N in {128, 256, 512, 1024} (12 settings); the extensive one uses `large_data`
(nu = alpha = 2) with N in {64, ..., 1024} (15 settings). The tiny twins are the same on a CPU in seconds (tests/test_linear_variants.py).

Two axes, both *linked*: an axis key may name several Config fields joined by `+`, and each of its values is a list with one entry per field, applied
together (`fct.exp.axis_fields`, `axis_values`). The first, `data.teacher+data.orthonormal_scale+data.center+data.latent_min+data.latent_max`, has
the three tasks as its values, so no other combination of those fields is run (a product would include Gaussian maps with a variance-matched scale,
which is refused). The second, `net.N+train.lr`, gives each N its own lr = 0.0128 / N, so the SGLD step h = N lr is the same at every N. A field
may be on one axis only, an experiment-owned field or `data.task` cannot be linked, and the directory label of a linked axis is its last path parts
joined by `+`, each entry rendered short (`N1024+lr1.25e-05`; a task reads `ortho+vm+center+latent_min-1_-1_-1+latent_max1_1_1`: strings abbreviated, a true flag as its name, number lists joined by `_`) and only nested or long entries hashed. `exp init --set` of a field any axis varies, linked or not, is refused (the axis would win silently). Readers of a setting's values use `axis_items` or `setting_config`, not `setting.axes["net.N"]`. exp.json hashes the built values of the linked axis as the list of its fields' values.

The schedule is in prior relaxation times, 1/r = beta / (h weight_lambda) = 1171.875 epochs at every N: burn-in 17600 epochs (15.02), then 101 samples one
relaxation time apart (`sample_int` 1172) to `n_epochs` 134800, a window of 100 relaxation times. `monitor_kind` is `mir`, since the spectrum monitor refuses
centred latents. The seed of the data is the experiment's fixed `seeds.data`, so the data are shared across seeds, while network initialisation and the Langevin noise differ. The arrays are
`jobs/linear_variants_finite.sh` and `jobs/linear_variants_extensive.sh`.

### The linear-ring presets

`linear_ring`, `linear_ring_equivalence` and `linear_ring_tiny` are the linear theory of `linear_theory.py` at
sigma = 0 (linear_teacher with an orthonormal teacher and latents on [0, 1], phi id, L = 1, SGLD in float64, grid
embeddings with box = N, `init = "prior"`, the spectrum monitor). Every size, lr, floor, run length, predicted and
exact number and cost is in the files' descriptions, which are the only copy; what follows is the design they share.
The analysis is `fct/linear_ring.py`.

- `linear_ring` is the whitened path at the base point and the path of every sweep (beta, k); its penalty twin
  `linear_ring_equivalence` differs only in `spatial.parametrisation`, lr and run length. They are two experiments
  (two ROOTs), not two settings of one, because the paths need different lr and n_epochs and an experiment's axes
  can only cross values; their common one-value beta axis makes them the same setting. Run plan: the two at the
  base point first, then the sweeps on the whitened path. `linear_ring_tiny` is a pipeline check that crosses
  `spatial.parametrisation` with `train.lr` and runs the diagonal (settings 0 and 3; setting 1 is refused at run
  start, setting 2 runs).
- Each real run takes a stated fraction of what its own run-start check accepts (penalty: N lr weight_lambda
  stiffness / (2 beta) < 1; whitened: N lr lambda_max(loss Hessian) < 1, checked only at the prior start), and the
  descriptions record the Euler inflation 1/(1 - step c / 2) that implies for the stiffest modes and, for the whitened
  path, the measured lr bias of the statistics, which can exceed the regime's accuracy budget. The lr values the
  descriptions quote are SGLD steps, N lr (the presets' lr fields are intensive).
- Sampling: one sample per member, its final state; B is the sample size and a shared field, not an axis.
  Statistics are read off the member-averaged final-state spectrum with bootstrap errors over members
  (`linear_ring.estimate`); the records feed only the relaxation diagnostic.
- Falsifiers are ring-averaged (`linear_ring.ring_statistics`): R(1)/R(0), R(ell)/R(0) (the Gaussian width at ell
  is a function of it), the band share over `spectrum.band_mask` and the ratio of the two leading modes' band
  powers. The q = 0 share and q_1/2 rest on one or two frequencies and are reported only. The frequencies the
  penalty floor raises are removed from both paths' spectra first (`linear_ring.unfloored_frequencies`): the
  penalty path inflates them by its Euler factor, which `predicted_spectra` does not model.
- The rules (`linear_ring.disagrees`, `paths_disagree`, `budget_se`, `regime_accurate`): an agreement test fails
  when |observed - predicted| exceeds FALSIFY_N_SE bootstrap SEs at the run's B, and the failure counts only if it
  persists after `exp extend` to FOLLOW_UP_FACTOR times B; two paths disagree when their deviations from their own
  predictions differ by more than EQUIVALENCE_N_SE combined SEs. A regime is accurate when |exact - predicted| is at
  most one SE at B_max = FOLLOW_UP_FACTOR x the base B, the largest B run, the follow-up extension included
  (`budget_se(law, base_B)`), which is also the bound a run's remaining relaxation must stay under. The base B is
  given explicitly: exp.json's B grows with `exp extend`, and the follow-up must not shrink its own budget. The
  notebook reads it from the experiment (`ring_view.recorded_base_B`: a setting's own B where net.B is an axis, else
  the `base_B` the first extension recorded, else B). The pipeline test deliberately uses a fixed rule instead
  (`pipeline_bounds`: tolerance and largest accepted bootstrap SE in delta-method SEs), so that it needs no
  follow-up run.
- `predicted_spectra` is the N -> infinity mean-field limit: it leaves out the readout's (n/2) log det C~ term, an
  O(n/N) correction that converges slowly (exact over predicted q = 0 power of mode 1 at the smoke geometry and
  beta = 10: 0.53, 0.69, 0.81, 0.90, 0.94 at N = 16, 32, 64, 128, 256, from an exact Gibbs sampler run off-repo).
  `linear_ring` is sized so that the exact posterior and the prediction differ on every falsifier by at most one SE
  at its B_max, while the data term moves each statistic from the prior by several SEs.
- Stationarity (`linear_ring.relaxation_fit`, `is_stationary`): A - C exp(-t / tau) is fitted to the member-averaged
  statistics of the records (tau on a log grid up to the span of the records, A and C by least squares). Over all
  records it measures the main relaxation; over a late window (`start`) it tests the end of the run: the deficit
  C exp(-t_end / tau) still to relax at the last record, with its bootstrap-over-members SE (floored at the SE of the
  window's mean, so a fit with tau inside the first record spacing cannot report 0 +- 0), must be below one SE at
  B_max, and so must that SE. A relaxation slower than the window shows as a drift at tau = span.

```python
Law(cfg, dataset, D (K, N), U (P, K), ell, B, keep (N,) bool)    # predicted_law(exp, index): one setting's prediction
unfloored_frequencies(cfg, dataset) -> (N,) bool                  # exact lambda_q >= min_rel_eig * max lambda, both paths
Statistic(kind, mode); statistic_list(K)                          # (lag1|lagl|band, 1..K) then (ratio, None)
ring_statistics(N, ell, keep=None) -> f((..., K, N)) -> (..., 3K + 1);  law_statistics(law)
member_covariance(D) -> (K, N, N); delta_method_se(law, B=None) -> (3K + 1,)
estimate(member_spectra (B, K, N), law, seed=0) -> (values, bootstrap SE)
map_correlation(first (B, K, N), last) -> (B,)                    # 1 for a frozen sampler, 0 for independent maps
relaxation_fit(epochs (R,), records (R, B, K, N), statistics, start=None, n_boot=RELAXATION_N_BOOT, seed=0) -> RelaxationFit(asymptote, amplitude, tau, deficit, deficit_se)
budget_se(law, base_B) -> (3K + 1,)                               # one delta-method SE at B_max = FOLLOW_UP_FACTOR x base_B
is_stationary(fit, budget) -> (S,) bool                           # |deficit| and its SE both below budget
regime_accurate(exact, law, base_B) -> (3K + 1,) bool             # |exact - predicted| <= budget_se(law, base_B)
disagrees(values, se, predicted) -> (S,) bool                     # beyond FALSIFY_N_SE bootstrap SEs
paths_disagree((values, se, predicted), (values, se, predicted)) -> (S,) bool   # deviations beyond EQUIVALENCE_N_SE combined SEs
pipeline_bounds(law) -> (largest bootstrap SE, tolerance)         # PIPELINE_SE_MARGIN and PIPELINE_N_SE x that, in delta-method SEs
# the notebook's measurements (Q = N/2 + 1 folded frequencies or lags); the curve parts' fields are the fct.draw plot_* arguments
measure_final(law, final (B >= 2, K + 1, N), hex_moments (B, 2), theta_counts (B, N_THETA_BINS), seed) -> FinalMeasurement(
    primary: Primary(stats, predicted, values, se, disagree), spectrum: SpectrumCurves, ratio: RatioCurve,
    profile: ProfileCurves, secondary: Secondary(..., unavailable {kind: reason}), angles: Angles | None (K = 3 only), B)
measure_relaxation(law, epochs (R,), records (R, B, K, N), base_B, start=None, seed) -> RelaxationView(curves, fit, stats, budget, stationary)
band_share_estimate(law, final (B, K, N), seed) -> (values, se, predicted) (K,)
kept(D, keep); normalised_autocorrelation(D); lag_profile(D, keep); folded_mode_ratio(D); exact_eigenvalues(cfg, dataset); prior_profile(law)
q_half_statistic(keep); share0_statistic(keep); hexatic_estimate(moments); latent_angles(Z, U) -> (6,); angle_marks(law); relaxation_curve(fit, t, t0)
statistic_name(stat, ell), statistic_mode(stat), statistic_label(stat, ell)   # one naming for every table and legend
Q_HALF_TOLERANCE = 1 (one frequency step), HEXATIC_MAX = 0.1 (the plan's P6 threshold; applied only at N B >= HEXATIC_MIN_SAMPLES = 1000, since uniform angles give |m| of order 1/sqrt(N B), 0.03 at 10^3, too close to the threshold below it), ANGLE_K = 3; q_1/2 is unavailable only on fct.spectrum.HalfPowerUndefinedError
```

The pipeline test (`tests/test_linear_ring_smoke.py`, marked slow, about a minute on one CPU thread) runs both
diagonal settings of `linear_ring_tiny` through the CLI. It checks the CLI, both parametrisations, the monitor and
the estimator, not the theory's data term: the prediction there is within a fraction of an SE of the prior alone,
and both settings start from the prior, so it also requires every member's final tuning maps to have decorrelated
from its initial ones (a frozen sampler would otherwise pass). The estimator follows from the predicted law: a
member's tuning map is a real stationary Gaussian field, so its power is D(q) chi^2_1 at q = 0, N/2 and D(q) Exp(1)
elsewhere, shared by q and -q (folding +-q gains nothing), and the delta method on the member mean gives each
statistic's SE. `tests/test_linear_ring_estimator.py` checks the estimator and the pipeline thresholds on ensembles
drawn from the predicted law first, including the percentile of bootstrap SE over true SE behind the pipeline margin.

## report.py and notebooks/

The results notebook `notebooks/modularity.ipynb` is generated: `notebooks/build_modularity.py` holds its source
(`build_notebook()`: the intro, parameter and setup cells, the markdown cell `explanations.MIR_EXPLANATION` (equations defining
the rates, rank bins, plug-in MI, preference, MIR, dead neurons, the raw MIR and its cardinality floor, the shuffled chance
baseline and the corrected MIR, and how to read the plots and tables; it restates `fct/modularity.py`, and a test checks its
numbers that have a source in the code (dead threshold `modularity.DEAD_TOL`, noise factor `modularity.NOISE_FACTOR`, the
`TrainConfig` monitor defaults) are filled in from it, and tests recompute the quoted floor examples and check the `$`/`$$` equations are balanced), a summary cell per task, then a cell per setting, each selecting its setting by name with
`find_result(RESULTS, task, {"net.L": L, "net.phi": phi, "train.rate_lambda": rate})`, so reordered axes fail loudly instead of mislabelling), and
`execute_notebook(nb, root)` runs a deep copy in a fresh kernel (no timing metadata, so equal runs give equal notebooks) after
`with_root` has put `ROOT = '<root>'` into the tagged parameter cell; the source `nb` stays output-free. In the source the cell
is `ROOT = None`, which falls back to `$FCT_EXP_ROOT`. `python notebooks/build_modularity.py ROOT` writes the executed
notebook to the git-ignored `tmp/modularity.ipynb` (it records the ROOT it was run on and its figures are large). Every code cell after setup is one `show(...)` call into `fct.report`,
which carries all logic and tests. Only the source notebook (`--no-execute`, no outputs) is committed.

```python
@dataclass SettingResult: setting; status ("done"|"partial"|"missing"|"stale"); directory (relative to ROOT); note; history, examples (ExampleOutputs), metrics, data_cfg, epoch, n_epochs
    # the data fields are None unless done, or partial with a readable checkpoint; epoch = epochs completed (n_epochs for done), n_epochs = the experiment's total
    # .provisional = status partial and history is not None (a running setting shown from its latest checkpoint); .progress = "epoch X of N" (ValueError if no data)
    # .mir_epoch = epoch of the last monitor call in the history: a checkpoint at epoch s never holds the monitor call of epoch s, so it lags `epoch`
    # note = why a partial setting has no data (dataset file missing, checkpoint unreadable or from another config)
@dataclass FinalMIR: task; labels; status; mir_epoch, epoch, n_epochs (per row; None unless provisional); raw, corrected, chance  (n_settings, 5) arrays, NaN for absent layers and settings with no data
    # .provisional (derived: partial with data); a provisional row holds the MIR of its latest monitor call (NaN if none yet), so the arrays
    # include provisional rows: use .finished_only() (provisional rows blanked) for any statistic. display_labels() add "* (MIR@m, ckpt e/N)"
    # to provisional rows (the MIR's epoch m is not the checkpoint's); row_status() gives draw.py's "provisional"

def exp_root_from_env() -> Path               # $FCT_EXP_ROOT; RuntimeError if unset
def load_results(root) -> list[SettingResult]   # one entry per setting in index order (36 for the modularity experiment); FileNotFoundError if no exp.json; ValueError if the axes lack net.L, net.phi or train.rate_lambda
    # (the report supports the modularity experiment; an experiment with those axes plus others, like lambda_exp, loads, and `setting_label` shows every axis so labels stay distinct)
    # read-only: nothing is generated, cached or written under ROOT (a running job may be writing to it); settings are read on the CPU,
    # validated against the config rebuilt from exp.json. done: from final.pt (StaleCacheError if written under another config).
    # partial: from the latest checkpoint via train.load_latest_checkpoint -> the same data as a done setting (history exactly as
    # checkpointed, examples and metrics from the checkpointed weights) plus epoch/n_epochs, status stays "partial". The checkpoint
    # being replaced while read is retried once. A checkpoint that cannot be read, is from another config hash, or is inconsistent
    # (corrupt file, StaleCacheError, epoch > n_epochs, weights that do not fit the net) gives status "partial", no data and a `note`; an unreadable
    # dataset file gives a note "dataset not readable". Exceptions that are not about a bad file (a bug in the model code) propagate.
    # A dataset file that is missing (done or partial) also gives "partial" with a note, no data. No checkpoint: "missing".
    # A checkpoint at epoch 0 or without a monitor entry loads (no loss curve / MIR yet; the prose says so).
def find_result(results, task, axes) -> SettingResult    # axes = {dotted path: value} of every axis but the task; LookupError if none or several match
def final_mir(results, task) -> FinalMIR        # last monitor call; ValueError for a done setting without monitor history
def mir_table_markdown(fm) / summary_text(fm) / overview_text(results) / setting_text(result)   # prose generated from the numbers
    # summary_text: "N of M settings finished, K provisional (still running)"; extremes of the corrected MIR over layer-cells with ties
    # listed; means pool the layer-cells where raw, corrected and chance are all finite and give their count. ALL statistics are over
    # FINISHED settings only (provisional rows are blanked first); provisional settings are listed apart with their epoch.
    # overview_text: "36 settings: 12 done, 4 partial (provisional), 20 missing" (+ ", N partial without data" for unusable checkpoints, ", N stale" for finished settings of another config or loss definition; a stale setting has a note, no data)
    # mir_table_markdown: provisional rows are named "label \* (MIR@m, ckpt e/N)" and a footnote (MIR from epoch m; checkpoint at epoch e of N) says the values are not final
    # setting_text raises ValueError naming any history key a DONE setting needs but lacks; a provisional one is headed
    # "partial, epoch X of N", says "so far", and states when there is no logged epoch or no MIR yet
def setting_items(result) -> list[str | Figure] # prose + loss curves + example outputs + MIR history; prose only (with the reason) if no data.
    # A provisional setting's figures are titled "<task> <label> — partial, epoch X of N"; a figure with no data yet (no logged epoch,
    # no monitor call) is omitted
def task_items(results, task) -> list[str | Figure]    # summary prose, table, draw.fig_mir_heatmaps
def show(items)                                 # the only IPython use
```

`draw.py` has the heatmaps: `plot_mir_heatmap(values, row_labels, row_status, title, ax, vmin, vmax, colorbar)` (NaN cells grey, unfinished
rows labelled with their status, ValueError instead of clipping a value outside [vmin, vmax]) and `fig_mir_heatmaps(panels, row_labels,
row_status, title)` (one shared scale [min(0, data), max(1, data)] and one colourbar; values outside [0, 1] are shown, not clipped).
A row status `draw.PROVISIONAL` ("provisional") keeps its values and gets an orange hatch (`PROVISIONAL_COLOR`, `PROVISIONAL_HATCH`) over the row;
the colour scale is computed from the finished rows only, so a provisional value cannot rescale the figure: its cell colour is clipped to the scale
while its printed number is exact (`fig_mir_heatmaps` says so in `PROVISIONAL_NOTE` under the panels). `fig_example_outputs(..., title="")` heads the figure; with a title the legend moves to the bottom
(constrained layout lets a top legend and a title overlap).
`train.load_latest_checkpoint(cache_dir, cfg, device, dtype) -> (net, history, epoch)` is the read-only counterpart of `load_trained` for the latest checkpoint
(OSError if none or if it fails twice; ValueError naming the file if unreadable, from another config, or its weights do not fit the net; the read is
repeated once after an OSError, e.g. a vanished file or a stale NFS handle during checkpoint rotation).

A missing setting, or a partial one without usable data, renders as one bold line naming it, the reason and its directory (relative to ROOT); its row in
the table and heatmap is labelled with the status. A running setting is drawn like a finished one but labelled "partial, epoch X of N" everywhere, its
table and heatmap rows are marked provisional, and it never enters a summary statistic, so a provisional number cannot be read as a final one. Prediction metrics are on the whole training set (the experiment has no held-out data).

## lrtune.py and lrplot.py (learning-rate tuning)

A separate tool with its own entry point, `python -m fct.lrtune` (not a subcommand of `python -m fct`; folding it
into `cli.py` is not planned for now). Every trial is a normal experiment: one ROOT per (lr, seed), `trial_root(base,
lr, seed)` = `BASE/lr_<lr:g>_seed<seed>`, written with `exp.run_setting`, so tuning uses the production path.

```python
# result rows: dict with the keys of COLUMNS (also the CSV schema, docs/archive/lr_tuning_results.csv)
COLUMNS = task, L, phi, rate_lambda, lr, seed, n_epochs, diverged, train_mse, heldout_mse, null_mse (held-out
          MSE of the zero net), loss (final regularised loss on the training data), max_spike, tail_drop,
          mir_corrected (final corrected MIR per layer, ';'-joined)
evaluate_setting(root, experiment, setting, held_out_seed) -> Row   # read-only; FileNotFoundError if not done or no
    # dataset cache; ValueError if the history lacks loss / monitor entries; held-out data from tasks.resample,
    # seed = training data seed + HELD_OUT_SEED_OFFSET
loss_curve_stats(history) -> {diverged, max_spike, tail_drop}   # >= 2 logged points, loss > 0 else ValueError
write_rows_csv / read_rows_csv(path)                            # typed round trip, ValueError on a wrong header
# pure table logic (no disk):
collapse_seeds(rows, keys)        # median over seeds per (setting, lr); collapsed rows have n_seeds, no seed
filter_rows(rows, seeds, n_epochs, lrs); learned_settings(rows, margin)   # learned = longest run beats 0.9 x null_mse
average_ranks(values, rtol)       # ties within rtol (TIE_RTOL = 1e-3) share the mean rank, non-finite last
rank_learning_rates(rows, tie_rtol, key) -> [Score]     # rank / gap to the setting's best, per (setting, lr)
select(scores) / select_by(scores, keys) -> Selection   # lowest mean rank among the fewest-failure lrs; ties listed
global_verdict(scores, max_median_gap=0.10, max_ratio=2.0) -> Verdict
report_markdown(rows, key="loss", learned_only, ...)    # a verdict only for key loss or learned_only
run_trials(template, base, lrs, seeds, indices) / collect_rows(...)     # I/O edge, resumable, BASE/timings.csv
# command line: init BASE --N --P --epochs [--device]; run / collect BASE --lrs [--seeds --tasks --layers];
#               report CSV... [--key loss|heldout_mse|train_mse --learned-only --seeds --n-epochs --lrs
#                              --max-median-gap --max-ratio --fig-dir]
```

lrplot.py draws one result column against lr per task and depth (`plot_metric_vs_lr(rows, task, L, key, best_lr,
logy, ax=None)`, `fig_metric_vs_lr(rows, key, ylabel, logy, best_by_group)`), in the shared `draw.STYLE_RC`
style; a diverged run is a red cross at the top of its panel.

## cli.py

```
python -m fct init CACHE_DIR [--set data.P=512 --set net.L=2 ...]   # writes config.json from defaults; refuses to overwrite unless --force
python -m fct train CACHE_DIR                                        # builds the monitor of train.monitor_kind (lazily, at its first call) when train.monitor_int > 0
python -m fct solve CACHE_DIR [--retry-no-saddle]   # no saddle reached by the back-off: one line, recorded, exit 0
python -m fct plot CACHE_DIR [--which all|learning|representation|neurons|training|solver|kernels]   # result-dependent figures -> CACHE_DIR/figures/
python -m fct plot-example CACHE_DIR                                 # result-independent figure

python -m fct exp init ROOT [--preset tiny|full] [--set n_epochs=100 ...] [--force]   # writes ROOT/exp.json; --set takes dotted keys like `init`
python -m fct exp list ROOT      # "<index> <task>/L{L}_{phi}_r{rate}" per setting
python -m fct exp count ROOT     # 36
python -m fct exp status ROOT [--stage train|solve]   # "<index> done|partial|missing|stale <members>/<B> <dir>" per setting (members of train/final.pt, "-" without one; B the setting's net.B; a solve may also be unhealthy, malformed or no-saddle), then "N done, N partial, N missing, N stale" (+ ", N unhealthy", ", N malformed", ", N no-saddle" when nonzero); with --stage solve, a last line names the ensemble settings (net.B > 1), whose solve is the theory alone
python -m fct exp run ROOT [--index i] [--stage train|solve] [--retry-no-saddle]   # train (default) or solve setting i (a SLURM array task); without --index, all settings in order; trains the members an extended setting lacks; a setting whose solve reaches no saddle point from the prior by the damping back-off is recorded and exits 0, and is skipped later unless --retry-no-saddle (solve stage only)
python -m fct exp extend ROOT --by K   # rewrite exp.json with B + K ("wrote ...: B 2 -> 5; ..."); refusals (K < 1, a net.B axis, a partial setting) are one stderr line, exit 1
```

The experiment subcommands exit 1 with one stderr line for a missing or invalid exp.json, an out-of-range index, or a setting whose
config.json differs from what exp.json builds (`ExpError`); an error raised by training itself propagates with its traceback.
`run` without `--index` continues past a failing setting, prints `error: setting i failed: <Type>: <message>` (and the traceback for
anything but a `ExpError`), and exits 1 listing the failed indices. With `--index`, an `InadequateSamplerError` from a solve
(the importance sampler cannot represent the problem; see `meanfield.py`) is one stderr line and exit 1, with no final.pt written; in
a run of all settings it is reported like any other failure and the remaining settings still run.

`--which all` (default) draws each figure whose inputs exist and lists the skipped ones — learning|representation|neurons|training need train/final.pt, solver needs meanfield/final.pt, kernels needs both; a single `--which` with missing inputs exits 1.

`--set` takes dotted keys and JSON-ish values (`--set net.phi=tanh`,
`--set data.cov=[[1,0],[0,1]]`); unknown keys fail loudly via pydantic.

## jobs/large_data.sh

The array job for the `large_data` preset: a short wrapper like `jobs/fct_solve.sh` that sets `FCT_LOG_NAME=large_data` and `FCT_ENTRY` and execs
`fct_exp.sh`, so it shares every option (`--submit`, `--dry-run`, `--list`, `--status`, `--index`), with its own `#SBATCH` header sized for the
preset (one GPU per setting, one setting per array task, whose `exp run --index $SLURM_ARRAY_TASK_ID` is the preset's N = 64 .. 1024 axis). The
header's time limit is the one the largest N needs; the estimate and its basis are in the script's comments. Written and dry-run only.

## jobs/fct_exp.sh

SLURM array over the experiment settings; written for the PI to submit. Tests exercise `--submit` only against a recording fake `sbatch` on PATH; agents never run it.

```
bash jobs/fct_exp.sh ROOT --submit [--index N|A:B]   # sbatch --array=0-35%4 (or =N, or =A-(B-1)%4), logs in <project>/tmp/logs/
bash jobs/fct_exp.sh ROOT --dry-run [--index N|A:B]  # print that sbatch command, run nothing
bash jobs/fct_exp.sh ROOT --list | --status      # `fct exp list` / `fct exp status`
```

`ROOT` is the first argument or `$FCT_EXP_ROOT`; it must exist and hold a `exp.json`. Array size comes from `fct exp count`.
After `fct exp extend ROOT --by K` the script is used unchanged: each array task's `exp run --index i` trains the members
setting i lacks (`tests/test_ensemble_extend.py` runs one task through the script); `--status` shows `members/B`.
`FCT_MAX_CONCURRENT` (default 4) caps running tasks; `FCT_PYTHON` overrides `<project>/.venv/bin/python`. Each task runs
`python -m fct exp run ROOT --index $SLURM_ARRAY_TASK_ID --stage train` on one GPU of partition `gpu`, excluding `gpu-380-10,gpu-380-12,gpu-380-14`.
`--index` applies to `--submit`/`--dry-run` only: `N` is one setting, `A:B` the half-open range of settings A .. B-1 (like a Python
slice; `0:10` is 0 to 9), both read as base 10; a range is capped by `FCT_MAX_CONCURRENT` like the full array; an empty range
(A >= B) or a range past the experiment size (B > count) fails. A comma in the project or python path is rejected
because `sbatch --export` is comma-delimited; a relative `FCT_PYTHON` is resolved against the caller's directory.
`tests/test_slurm_script.py` puts a fake `sbatch` on PATH: non-submit actions must never call it; `--submit` is only exercised against it.

`jobs/fct_solve.sh` is the same array job at the solve stage: a short script that sets `FCT_STAGE=solve`, `FCT_LOG_NAME=fct_solve`
and `FCT_ENTRY` (the script `--submit` hands to sbatch) and execs `fct_exp.sh`, so the two share every option, the
fake-sbatch tests. Its `#SBATCH` header is a copy of `fct_exp.sh`'s (job name `fct-solve`, one GPU per task), because sbatch reads
the header from the submitted file; a test checks that the two agree apart from `-J`. Each task runs
`python -m fct exp run ROOT --index $SLURM_ARRAY_TASK_ID --stage solve`; `--status` shows the solve stage; logs are
`tmp/logs/fct_solve_%A_%a.{out,err}`. Resubmitting is safe: a finished solve is skipped, a partial one resumes. Written and dry-run
only, like the train script.

## spatial.py (spatial embeddings and weight kernels)

Every unit of the input, each hidden layer and the output gets a position on the torus `[0, box)^d` (default `d = 1`, a ring).
The weight prior of layer l is `K^l = K^post (x) K^pre` and the penalty is `M = K^{-1}`, built per factor. `Config.spatial`
turns it on in training (see "Spatial weight prior in training" below). The maths (wrapped Gaussian, truncation, floor, orientation of the readout)
is stated once, in the module docstring of `fct/spatial.py`.

```python
# config (strict pydantic, like fct.config)
EmbeddingSpec(kind="grid"|"random", shape=None, seed=0)   # grid shape must multiply to n, None -> n points for d = 1; random takes no shape
KernelSpec(length_scale=0.1, amplitude=1.0)               # length_scale in the same units as box
PopulationSpec(embedding, kernel)
SpatialConfig(d=1, box=1.0, input, hidden, output, min_rel_eig=1e-6, lambda_max=None, parametrisation="penalty")   # hidden 1..L share `hidden`; grid in d > 1 needs a shape; lambda_max > 0 or None (see "lambda_max"); parametrisation "penalty" | "whitened"

# pure computation (float64, CPU)
make_embedding(spec, n, d, box, index=0) -> Embedding(positions (n, d), box)   # local generator: global RNG untouched
torus_distance(x, y, box) -> (n, m)                       # Euclidean norm of per-axis minimum-image differences (figure only)
periodic_gaussian_kernel(x_post, x_pre, length_scale, box, amplitude) -> (n_post, n_pre)   # wrapped Gaussian, diagonal = amplitude
wrapped_gaussian_profile(delta, length_scale, box, amplitude)   # the kernel along one axis (the analytic curve in the figure)
penalty_matrix(K, min_rel_eig) -> (M, FloorReport(n_floored, fraction_floored, n_negative, cond_before, cond_after))
whitening_matrix(K) -> S                                  # K^{1/2}, symmetric PSD, eigenvalues clamped at 0 (no floor); raises on a clearly negative one
floored_square_root(K, min_rel_eig) -> S_floored          # (M^{-1})^{1/2}: the square root of the floored kernel the penalty encodes; whitening_matrix(K) bit for bit when nothing is floored
build_spaces(cfg, m, N, L, n_out) -> [LayerSpace(layer, pre, post)]   # L + 1 layers; M_pre, M_post properties; each Population has K, M, report, S, S_floored
weight_quadratic_form(W, M_rows, M_cols) -> Tensor        # tr(M_rows W M_cols W^T), any dtype/device; identity factors give W.square().sum() exactly; W (..., r, c) gives one value per matrix
parameter_factors(spaces) -> {"U" | "J.k" | "V": (M_rows, M_cols)}   # factors of each MLP weight in its STORED orientation (V: (M_pre, M_post))
whitening_factors(spaces) -> {"U" | "J.k" | "V": (S_rows, S_cols)}   # the same, with S: W = S_rows xi S_cols (see "Spatial weight prior in training")
floored_whitening_factors(spaces) -> {"U" | "J.k" | "V": (S_fl_rows, S_fl_cols)}   # the same, with S_floored: the penalty path's prior draw
data_kernel(psi (P, n_pre), K_pre (n_pre, n_pre)) -> (P, P)           # A = psi K_pre psi^T / n_pre: the data factor of the paper's Phi^{mu nu}_ij = K^post_ij A_{mu nu} (eq. phi-diagonalised); K_pre = I gives psi psi^T / n_pre
spatial_kernel_pairs(A (P, P), K_post (n, n), trials) -> (S, S, n, n)   # block [s, t] = A[trials[s], trials[t]] * K_post; ValueError on non-square inputs and on trials empty or outside 0..P-1
```

Populations are indexed 0 (input, m), 1..L (hidden 1..hidden L, N), L + 1 (output, n_out); layer l maps population l to l + 1,
matching `MLP`: U is layer 0, J_1..J_{L-1} the hidden layers, the readout layer L. The post `Population` of layer l is the same
object as the pre `Population` of layer l + 1 (embedding, K, M computed once per population object). A random
embedding draws from a generator seeded `embedding.seed * 1000 + population index` (at most 1000 populations),
so populations differ, runs repeat and no two (seed, index) pairs collide. `MLP.V` is stored (pre, post): for
layer L the weight in (post, pre) orientation is `V.T`.

The floor. `M` is the inverse of `K` with eigenvalues floored at `min_rel_eig` times the largest. A smooth kernel has many
eigenvalues below that: at the defaults (`length_scale = 0.1`, `min_rel_eig = 1e-6`) 83% of a 100-unit ring's eigenvalues are
floored. So the floor is where the prior's near-zero-variance directions are capped, and it defines `M` on that subspace;
`FloorReport` gives the floored fraction and `n_negative` (eigenvalues below `-1e-10` times the largest, which is an error:
`penalty_matrix` raises). Whether to replace the floor by a nugget, `M = (K + sigma^2 I)^{-1}`, is pending a PI decision.

The scale `lambda_max`. With `SpatialConfig.lambda_max` set, every population's kernel is `K = lambda_max * G / lambda_max(G)`,
where `G` is the unit-amplitude wrapped Gaussian of that population and `lambda_max(G)` its top eigenvalue (computed per
population: random embeddings differ between populations and seeds). Each `K` then has top eigenvalue `lambda_max`, and layer l's
prior `K^post (x) K^pre` has `lambda_max^2`. The floor and `penalty_matrix` act on the scaled `K` unchanged, and `Population.scale`
records the factor applied (1.0 when unset). `lambda_max` absorbs the overall scale of the prior, so `Config` requires
`train.weight_lambda == 1` and `SpatialConfig` requires every `kernel.amplitude == 1`; each error names its field. A `spatial.lambda_max`
experiment axis works as any spatial axis (the experiment's `weight_lambda` must be 1). While unset, the field is left out of the section hash,
so every hash from before it existed is unchanged.

## Spatial weight prior in training

`Config.spatial = SpatialConfig(...)` replaces the weight L2 norm of the training loss by the spatial prior; `None` (the
default, and what every `config.json` written before the field existed loads as) keeps the L2 norm, bit for bit.

- The penalty. `weight_l2 = sum_l tr(M^post_l W_l M^pre_l W_l^T)` over the L + 1 weights with `W_l` in (post, pre)
  orientation (`U`, `J_k`, `V.T`), which is `sum_l w_l^T (M^post (x) M^pre) w_l` with `w_l` the row-major `vec(W_l)`
  (equivalently `M^pre (x) M^post` with the column-major vec); the Kronecker matrix is never formed. The populations are
  those of `build_spaces(cfg.spatial, m=D_in, N, L, n_out=D_out)`: the first layer's pre is the input embedding, the
  readout's post the output embedding. A spatial prior refuses `net.bias`; `make_weight_penalty` raises if the net has a parameter the
  prior does not cover, so a parameter added later cannot silently drop out of the loss.
- Convention: the penalty function carries NO coefficient, so identity factors give exactly the plain sum of squares; the loss
  multiplies it by `prior_coefficient = weight_lambda / (2 beta)` (see "Prior scaling convention"), the same coefficient as for the L2 norm. The history and log key stays `weight_l2` (it holds the
  raw value) so plots and logs keep one schema. Mapping to the Latex `P_weight = 1/2 sum_l W M^l_tex W` under SGLD at
  inverse temperature `beta`: `beta * weight_lambda / (2 beta) * tr(...) = P_weight` gives
  `M^l_tex = weight_lambda (M^post (x) M^pre)`, so the prior covariance is
  `K^l_tex = (K^post (x) K^pre) / weight_lambda`, for every `beta`. For identity kernels this is the L2 case, variance `1 / weight_lambda`.
- The rate penalty is not spatial: `rate_lambda / (2 beta) * sum phi^2` (`rate_coefficient`), identity `G = rate_lambda I`.
- The matrices `M` are built once per `train` call (float64 on the CPU, then cast to the net's dtype and device). They are
  not parameters and not checkpointed: a resumed run rebuilds them from the config, so resume is exact.
- Hash: the `spatial` section enters `section_hash` with `train` only when it is set, so the caches of runs without it keep
  their hashes (pinned in `tests/test_spatial_prior.py`), and a run trained without the prior is stale for a config with it.
  Within it `lambda_max` and `parametrisation`, and `net.init` in the net section, follow "Fields added after artefacts
  existed": every penalty run started from the standard draw keeps its hash, and a whitened run, or a run started from
  the prior, has a new one.
- SGLD stability. The prior's stiffest curvature is `(weight_lambda / beta) lambda_max(M^post) lambda_max(M^pre)`, which a wide
  kernel makes large (up to `1 / (min_rel_eig * lambda_max(K))` per factor). An Euler step diverges once
  `N lr * weight_lambda / (2 beta) * lambda_max(M^post) lambda_max(M^pre) >= 1` (the step is N lr), so `make_weight_penalty` raises for SGLD before the
  first step. The check is necessary, not sufficient (the data and rate terms add curvature). Adam rescales its steps and
  is not checked.
- Initial law (`net.init`). Under `"standard"` (the default, and the only start before the field existed) every
  parameter is iid `N(0, 1)`, far from the prior for a wide kernel. Under `"prior"` W is drawn from the prior the loss
  encodes, from the same standard-normal draw `z`: `W0 = S_fl,post z S_fl,pre / sqrt(weight_lambda)` with `S_fl` the
  square root of the floored kernel `M^{-1}` (`floored_square_root`); without a spatial prior `z / sqrt(weight_lambda)`.
  It needs `weight_lambda > 0` and enters the net hash only as `"prior"`.
- Not covered: the mean-field solver still assumes the L2 prior.

The whitened parametrisation (`spatial.parametrisation = "whitened"`; the default `"penalty"` is everything above).
The floor caps the prior's soft modes (`lambda_q^eff = max(lambda_q, min_rel_eig * lambda_0)`) and makes SGLD stiff
(the bound above scales as `1 / min_rel_eig`). Under `"whitened"` the trained parameters are `xi`, one per weight, with
`W = S_post xi S_pre`, `S = K^{1/2}` the symmetric PSD square root (`spatial.whitening_matrix`: eigenvalues clamped at
0, no inversion, no floor; `Population.S`, `whitening_factors(spaces)` per parameter in its stored orientation like
`parameter_factors`), and the penalty is the plain `|xi|^2` with the unchanged coefficient `weight_lambda / (2 beta)`, so
`Cov(vec W) = (K^post (x) K^pre) / weight_lambda` exactly for every spectrum and the prior curvature is
`weight_lambda / beta` in every direction of `xi`. The two paths share data, seeds, loss coefficients, monitor,
history keys and checkpoint layout; how their dynamics differ is below ("Dynamics").

- How the net applies it. `Config` requires `net.init = "prior"` under `"whitened"` (a start away from the prior
  would contradict the reason for the parametrisation), and `make_net_from_config` (train.py) builds the net with
  `whitening=whitening_factors(spaces)` and `init_std = weight_lambda ** -0.5`, so `xi ~ N(0, I / weight_lambda)` is a
  draw from its prior and every direction the data does not touch starts in equilibrium. With nothing floored the
  penalty path's `"prior"` start is the same `W0` bit for bit (same `z`, and `S_floored` is then `S`). The net holds `xi` as its parameters under the unchanged
  names `U`, `J.<k>`, `V` and the factors in a `Whitening` submodule of non-persistent buffers; `forward` materialises
  `W = S_rows xi S_cols` each call (two extra small matmuls per weight per step) through `effective_weights(net)`,
  which for a plain net returns the parameters themselves (the same tensors, so the penalty path is bit for bit what it
  was). SGLD and Adam iterate `net.parameters()`, i.e. `xi`, unchanged. Ensembles share one set of factors between
  members (`EnsembleMLP` refuses members whose factors differ) and `member(b)` hands a copy to the member.
- Readers. Everything that calls the net (`net_kernels`, the monitors, `tuning_view`, `example_outputs`) sees `W`
  through the forward pass. Anything that reads a weight matrix reads `effective_weights(net)[name]`, never `net.U`
  (which is `xi` under whitening): `phase_view.weight_kernels` and the spatial notebook's `order_weights` /
  `ordered_kernel_comparison` calls do. `select_member` / `member(b)` carry the factors, so a member is read like any net.
- Checkpoints. `net_state_dict` holds `xi` under the parameter names and nothing else (the factors are not in the
  state dict, like the penalty matrices); `_net_from_payload` rebuilds the net through `make_net_from_config`, which
  recomputes the factors from the config, so `load_trained`, `load_latest_checkpoint` and resume restore the net exactly.
  `train` and `make_weight_penalty` raise if the net's parametrisation is not the config's (a plain net under
  `"whitened"` or a whitened net under `"penalty"`), since the loss would otherwise silently take `xi` for `W`.
- Run-start checks (SGLD only; Adam rescales its steps). Both paths refuse a step the prior's stiffest curvature cannot
  take at its step N lr, with the curvature of the parameters actually trained: `N lr * weight_lambda / (2 beta) *
  lambda_max(M_post) lambda_max(M_pre) >= 1` under the penalty, `N lr * weight_lambda / (2 beta) >= 1` under whitening
  and without a spatial prior (the plain `|W|^2` has stiffness 1 too). The message names lr, N and the bound on lr. That bound misses
  the data term's curvature, so a whitened run additionally estimates `lambda_max` of the loss Hessian at the initial
  net on the dataset (`largest_hessian_eigenvalue`: Lanczos on Hessian-vector products from a local generator, so the
  training RNG stream is untouched, which raises rather than return an unconverged value; power iteration would find
  the eigenvalue of largest magnitude, which may be negative, and converges slowly when two are close), refuses `N lr * lambda_max >= 1` (half the divergence limit, naming
  `lr`, N, `lambda_max` and the bound on lr) and logs the value otherwise (`SGLD step check: ...`). It runs on a fresh start only; a
  resumed run passed it when it started.
- Dynamics. The two paths sample the same law by different dynamics, and nothing here fixes how runs on them are
  compared.
  - SGLD on `xi` is, in `W`, Langevin dynamics preconditioned by `S^2 = K_post (x) K_pre`: `vec W = (S_post (x) S_pre)
    vec xi` is linear, so a step `-lr grad_xi L + noise` is `-lr (K_post (x) K_pre) grad_W L` plus noise of covariance
    `(2 lr / beta) (K_post (x) K_pre)` in `W`. The stationary law is the same `exp(-beta L(W))`, up to the eigenvalue
    floor of the penalty path; the relaxation times differ. Under the penalty a prior mode of variance `lambda`
    relaxes in about `beta lambda / (weight_lambda lr)` steps: the fine modes (small `lambda_q`, the largest prior
    curvature `weight_lambda / (beta lambda_q)`) relax fastest and set the step bound, and the coarse modes (large
    `lambda_q`) relax slowest. Under whitening every prior mode relaxes in `beta / (weight_lambda lr)` steps.
  - The same `train.lr` is therefore a different step in `W` on the two paths (scaled by `K_post (x) K_pre` under
    whitening). Adam is not invariant under the reparametrisation (its moments are elementwise, in `xi` or in `W`), so
    its trajectories differ; only its fixed point, the MAP, agrees, up to the floor.
  - `grad_norm` and `param_msd` are measured in the coordinates trained: `xi` under whitening, `W` under the penalty.
    `weight_l2` is the same quantity on both paths, the prior's quadratic form `vec W^T (K_post (x) K_pre)^{-1} vec W`
    (`|xi|^2` under whitening), with the floored kernels under the penalty.
  - A singular `K` (or one with eigenvalues below round-off) confines `W` to the range of `S` under whitening: that is
    the exact, degenerate prior. The penalty path instead gives those directions the floor's variance
    `min_rel_eig lambda_max(K)`, so the two differ there.
- Hash. `parametrisation` enters the train hash only as `"whitened"` ("Fields added after artefacts existed"), so every
  penalty hash is unchanged and a whitened run has a new hash; `Config` requires `weight_lambda > 0` under whitening (the prior
  `N(0, K / weight_lambda)` and the initial draw need it). `min_rel_eig` is unused under whitening but still hashed.
  An experiment may run `spatial.parametrisation` as an axis (`--axis 'spatial.parametrisation=["penalty","whitened"]'`,
  with `--set init=prior`, since every axis value is validated against the experiment's base) to train the two side by
  side.

## spectrum.py (tuning-map spectra on the ring)

Pure functions on torch tensors (any floating dtype and device; the dtype is preserved): hidden activity
`h (P, N)` of N neurons over P patterns, neuron i at ring site i (the grid embedding of `spatial.py`), becomes
tuning maps, their unitary-DFT power, the null-direction power and summary statistics. No file I/O, no `Config`.
Every function raises `ValueError` on a bad shape, a non-float or non-finite input, `K >= P`, or a basis that is
not orthonormal (`TypeError` for a non-tensor). Spectra are in FFT order, `q = 0, 1, .., N/2, .., -1`. Every
function except `latent_basis` takes leading batch dims `...` (records, members); a summary of one map `(N,)` is a
Python number, of `(..., N)` a tensor `(...)`. Index convention: `u_k` is column k-1 of `U` and row k-1 of `t`, so
the angle uses rows 1 and 2 of `tuning_maps`.

Every estimator is per network: one trained network, or one ensemble member, gives one sample of each spectrum
and summary, and spread is taken across members (`member_mean_sem`, or `bootstrap_members` for a statistic of the
member-averaged spectrum such as q_1/2 or a share of the mean spectrum). `average_records` / `record_sem` pool the
records of one chain and are a diagnostic of burn-in and mixing, not an estimator: one SGLD chain is not trusted
to visit independent networks.

```python
latent_basis(factors: Mapping[str, Tensor]) -> LatentBasis(U (P, K), s2 (K,), Z (P, K))
    # Z = [z0 .. z{K-1}] stacked by index (z10 after z9; other keys and colliding names such as z1/z01 raise); thin SVD
    # Z = U S V^T, s descending, columns flipped so 1^T u_k >= 0; s2 = S^2 (measured, finite-P). Precondition: u_1 is the
    # mean direction, s_1^2 / s_2^2 >= 2 (K >= 2) and cos(u_1, 1) >= 1/2 * sqrt(3K/(3K+1)); symmetric latents raise (below)
tuning_maps(h (..., P, N), U (P, K)) -> t (..., K, N)          # t = U^T h, t_{k,i} = u_k^T h_i
power_spectrum(t (..., N)) -> d (..., N)                       # |fft(t, dim=-1) / sqrt(N)|^2, no mean subtracted
null_power(h (..., P, N), U (P, K)) -> (..., N)                # sum_p |fft(r_p)/sqrt(N)|^2 / (P - K), r = h - U U^T h (U_perp never formed)
mode_spectra(h (..., P, N), U (P, K)) -> (..., K + 1, N)       # rows 0..K-1 power_spectrum(tuning_maps), row K null_power: one monitor record
fold_q(d (..., N)) -> (..., N/2 + 1)                           # (d_q + d_{-q}) / 2 at |q| = 0..N/2; N even
autocorrelation(d (..., N)) -> R (..., N)                      # R(Delta) = (1/N) sum_q d_q e^{2 pi i q Delta / N} = ifft(d).real
half_power_q(d (..., N)) -> int | (...) int64                  # largest |q| with d_q - d_{N/2} >= (d_0 - d_{N/2}) / 2; N even; of a MEAN spectrum; raises HalfPowerUndefinedError (a ValueError) if d_0 < d_{N/2}
spectrum_summary(d (..., N)) -> Summary(share0, lag1, d0, d_nyq, R (..., N))   # share0 = d_0 / sum_q d_q, lag1 = R(1)/R(0); per record
gaussian_width(R (..., N), ell) -> float | (...)               # sqrt(-ell^2 / (2 ln(R(ell)/R(0)))); ell an integer lag in 1..N-1
contrast_angle_statistic(t2 (..., N), t3 (..., N)) -> float | (...)   # <cos 4 theta_i> over neurons, theta_i = atan2(t3_i, t2_i) on (-pi, pi]
theta_histogram(t2 (..., N), t3 (..., N)) -> (..., 36) int64   # counts on the fixed bins (-pi + j w, -pi + (j+1) w], w = 2 pi / 36
hexatic_moment(t2 (..., N), t3 (..., N)) -> complex (...)      # <e^{6 i theta_i}> over neurons; always a tensor (complex64 / complex128 as the input), 0-d for one map
average_records(records (R, ...), burn_in) -> (...)            # mean over records[burn_in:] of one chain (diagnostic)
integrated_autocorr_time(records (R, ...), burn_in) -> TauEstimate(tau (...), reliable (...) bool)   # 1 + 2 sum_k rho_k, Geyer's initial monotone sequence; NaN where not reliable
record_sem(records (R, ...), burn_in) -> SemEstimate(sem, tau, reliable)   # sem = sqrt(C(0) tau / n), n_eff = n / tau; NaN exactly where not reliable
member_mean_sem(values (B, ...)) -> (mean (...), sem (...))   # across independent members: std (ddof 1) / sqrt(B), B >= 2
band_half_width(N) -> int                                      # q_b = floor(3 N / 64 + 1/2), rounded half up: |q| <= 3 at N = 64
band_mask(N, q_band=None) -> (N,) bool                         # |q| <= q_b in FFT order: the one band definition
band_share(d (..., N), q_band=None) -> float | (...)            # sum_{|q| <= q_b} d_q / sum_q d_q, unfolded; q_b = band_half_width(N) unless given
bootstrap_members(values (B, ...), statistic, n_boot=1000, seed=0) -> (estimate, sem)   # statistic(values.mean(0)) and the std (ddof 1) of the
    # statistic over n_boot resamples of the members with replacement; statistic must batch over leading dims; own generator, B >= 2
```

The latent basis needs latents on `[0, a]`. Then `u_1` is the mean direction, `s_1^2 / s_2^2 -> 3K + 1` and the
cosine of `u_1` with the constant pattern vector is `sqrt(3K/(3K+1))` (0.95 at K = 3). For symmetric latents (on
`[-a, a]`) the K singular values are degenerate up to `O(P^-1/2)` noise, the SVD frame is a random rotation of col(Z)
(at P = 256, K = 3: s2 = 93, 82, 72 and cos(u_1, 1) = 0.07), and `latent_basis` raises, saying the mean direction is
undefined. It requires `s_1^2 / s_2^2 >= 2` (K >= 2) and the cosine at half its `[0, a]` value (the only check at
K = 1, which is therefore the weakest case). Simulated false rejection of `[0, a]` latents / false acceptance of
symmetric ones, both checks, 2 x 10^5 draws per cell:

| P  | K = 1      | K = 2         | K = 3     | K = 4     |
|----|------------|---------------|-----------|-----------|
| 16 | 0 / 8.3%   | 5e-6 / 1.73%  | 0 / 0.73% | 0 / 0.40% |
| 32 | 0 / 1.31%  | 0 / 0.064%    | 0 / 0.011%| 0 / 0.005%|
| 64 | 0 / 3.4e-4 | 0 / 0         | 0 / 0     | 0 / 0     |

At P = 16, K <= 3 the two distributions overlap, so no threshold has near-zero false rejection with false
acceptance below 0.1%. The presets run at P = 256, where none of this matters.

`half_power_q` is a statistic of a mean spectrum (over records or members). In one record `d_0` and `d_{N/2}` are
single chi^2 draws whose order is noise: a map with mean `D_0 = 100 D_{N/2}` has `d_0 < d_{N/2}` with probability
`(2/pi) atan(sqrt(D_{N/2}/D_0)) = 6%`, and `half_power_q` raises on any such spectrum (counting them). So
`spectrum_summary` leaves it out and returns only what is defined per record.

`null_power` projects out col(Z) before the FFT. Subtracting the latent power from the total would cancel
catastrophically when the null floor is far below the latent power (at sigma = 0 the floor is 0, and the
subtraction left values of either sign at 1e-14).

The angle statistic needs the orthonormal frame `(u_2, u_3)`: tuning to an oblique pair such as the raw
`(z_2, z_3)` squeezes an isotropic cloud along the bisector and biases it negative (for unit-variance tunings with
correlation rho, `<cos 4 theta> = -r^2`, `r = (sqrt(1+rho) - sqrt(1-rho)) / (sqrt(1+rho) + sqrt(1-rho))`). `atan2`
can return `-pi`; it is mapped to `pi`, so `theta_histogram` bins are right-closed on `(-pi, pi]` and histograms of
records and members sum. A silent neuron (`t2 = t3 = 0`) has `theta = 0` and counts as axis-aligned. "Axis-aligned"
means aligned with the SVD contrast axes `(u_2, u_3)`, not with the latents: at K = 3 the three latents project onto
the contrast plane 120 degrees apart, so `cos 4 theta` does not detect tuning to individual latents.

Tuning to single latents is measured by the frame-free statistic `|<e^{6 i theta}>|` instead. Three directions 120 degrees apart have the
same `6 theta`, so neurons each tuned to one of three latents give a modulus near 1 (above 0.99 at P = 4096 with the
frame of `latent_basis`), and a rotation-invariant `(t2, t3)` gives `O(N^-1/2)` (`|m|` is Rayleigh with `E|m|^2 = 1/N`).
Rotating the tunings by phi, that is the frame `(u_2, u_3)` by -phi, multiplies the moment by `e^{6 i phi}`, so the
modulus does not depend on where the SVD puts `u_2` in the contrast plane. `hexatic_moment` returns the complex mean:
moments average across members and records, moduli do not (the modulus of a mean is not the mean of moduli). A
silent neuron has `theta = 0` here too. The moment, like every angle statistic, is meaningful only at K = 3, where
`(u_2, u_3)` spans the whole contrast space; for K >= 4 the contrasts u_2..u_K have near-degenerate singular values and
`(u_2, u_3)` is whichever plane of them the SVD returned.

`record_sem`: `rho_k = C(k) / C(0)` from the biased autocovariance of the records after burn-in (FFT, zero-padded
to 2n). `tau` is Geyer's initial monotone sequence estimator (Geyer 1992): the pairs `Gamma_m = rho_{2m} +
rho_{2m+1}` are summed over their initial positive run, made non-increasing, `tau = -1 + 2 sum_m Gamma_m`, over lags
up to n/2. Pairing cancels the alternation of an anticorrelated component, so a slow component under it is still
seen (a cut-off window such as Sokal's stops at lag 1 there and reports tau about 1 for a chain with tau = 7.8), and
`tau < 1` is returned for anticorrelated records. Geyer's estimator is biased low for strongly alternating records
(AR(1) with phi <= -0.8), and at phi about -0.9 it often gives `tau <= 0`.

Reliability is per element, never per call: these are burn-in diagnostics, and one slow element must not fail a
monitor-sized call. An element is unreliable when its pairs stay positive to lag n/2, when `tau <= 0`, or when the
chain holds fewer than 20 correlation times (`n < 20 tau`, judged on the estimated tau, which is itself biased low on
short chains: at n = 1000 a third of tau = 80 elements pass). Unreliable elements get NaN in `tau` and `sem` and
False in `reliable`; callers must read `reliable`, and a NaN never appears without its mask saying why. Only bad
input (shape, dtype, non-finite) and fewer than 200 records after burn-in raise; with independent records, 2.6e-5
of elements are marked unreliable at 100 records, one in 1.3 x 10^6 at 150 and none at 200. Records are constant
when `C(0) <= (8 eps max(|mean|, tiny))^2` (rounding leaves a constant within 3 eps |mean| of its mean); they give
`tau = 1`, `sem = 0` and `reliable = True`.

## linear_theory.py (the linear theory from a config)

The predictions of `latex/notes/linear_solution_limits.tex` (the per-mode solution, eq:linear-soln) and
`linear_without_ansatz.tex` (the master equation, eq:master) for a linear one-hidden-layer network on a ring, trained by
SGLD, as pure functions of the `Config` that configures the run and its `Dataset`. The maths and the dictionary from
theory symbols to config fields are stated once, in the module docstring; `latex/notes/fct_experiment_plan.tex` (Section
D4, the dictionary, Appendix "Reproducing the numbers") is the source. Float64 numpy throughout; tensors are accepted as
inputs.

```python
theory_rate(cfg) -> float                  # r, the rate coefficient of (r/2) sum phi^2 in beta L: train.rate_lambda (the loss scales it by 1 / (2 beta))
ring_spectrum(K) -> (N,)                   # lam_q of a symmetric circulant kernel, DFT order (round-off negatives -> 0, real ones raise)
latent_matrix(factors, K) -> Z (P, K)      # z0..z{K-1} as columns; missing or extra z{i} raise
uniform_latent_s2(P, K, a) -> (K,)         # the P >> K formula: P a^2 (3K+1)/12 then P a^2/12
network_parameters(cfg, dataset, sig2=0.0, exact_kernel=False) -> NetworkParameters(N, m, n, P, lam, lam0, lam_bar, k0, k1, beta, delta, sig2, r)
theory_parameters(cfg, dataset, sig2=0.0, exact_kernel=False) -> TheoryParameters(... , n_latents, U, s2, sx2, sy2)   # orthonormal teacher, latents on [0, a]
# both parameter dataclasses hold numpy arrays and compare and hash by identity (eq=False)
noise_floor(sig2, r) -> sigma_0^2;  prior_shrunk_variance(lam, sx2, sig2, r) -> pi_q;  pi_lam(lam, sx2, sig2, r) -> h_q = lam_q pi_q
physical_root(h, sy2, delta) -> c          # bisection on the branch c > sqrt(sy2 max h), from the next float above the pole
solve_mode(lam, sx2, sy2, sig2, r, delta) -> Mode(c, d (N,), tau);  per_mode_spectrum(...) -> (c, d);  target_strength(lam, sx2, sy2, sig2, r, c) -> tau
predicted_spectra(cfg, dataset, sig2=0.0, exact_kernel=False) -> Prediction(d (K, N), null_floor, c (K,), tau (K,), params; .lam, .U, .s2)
predicted_summary(d) -> PredictedSummary(q_half, share0, lag1)    # of one predicted (mean) spectrum, via fct.spectrum
ansatz_free_kernel(cfg, dataset, sig2=0.0, exact_kernel=False) -> C~ (P, P)   # the fixed point of eq:master for the dataset's actual Gram matrices
```

`network_parameters` validates the config against the theory and fails loudly otherwise: one hidden layer, `phi = "id"`,
the `linear_teacher` task, `train.optimizer = "sgld"` (Adam gives a MAP point, not samples of exp(-beta L)), a spatial
prior on a `d = 1` grid ring whose input and output kernels are multiples of the identity, `dtype = "float64"` (a
float32 run casts M to float32 and trains with a prior whose coarse lam_q are off by 1-2%), and a dataset of shape
(`data.P`, m) and (`data.P`, n) with finite entries. k0 and k1 are the input and output kernel amplitudes over
`train.weight_lambda` (Cov(W) = K / weight_lambda for every layer) and delta = P n / (beta k1). lam_q is by default the
spectrum of the prior the run trains with, N(0, M^{-1}) with M = `post.M`: max(lam_q of K, `report.floor`), the floor rule
of `penalty_matrix` (`min_rel_eig` times K's top eigenvalue, after any `lambda_max` rescaling), computed from K rather
than by inverting M, which would lose log10(1 / min_rel_eig) digits on the coarse modes (37 of 64 frequencies are
floored in the common setting). Under `spatial.parametrisation = "whitened"` the run trains with N(0, K) itself, so the
default is K's spectrum; `exact_kernel=True` gives K's spectrum on the penalty path too. `tests/test_linear_theory.py` ties k0, k1, delta, r and the floor to the loss that
`fct.train._step` builds, so a change to how the trainer scales a term fails there. `sig2` is an explicit argument because no config field
holds the input noise: sigma -> 0 is the default, and at `sig2 = 0` a null mode and every frequency with lam_q = 0 get
d_q = 0 exactly (nothing divides by sigma).

The per-mode weights sx2 = k0 c_X s2 / m, sy2 = c_Y s2 / k1 use the singular values of Z, which is the theory only for an
orthonormal teacher up to a scale (X X^T = c_X Z Z^T, Y Y^T = c_Y Z Z^T). `theory_parameters` and `predicted_spectra` therefore
require `W_X` and `W_Y` in `dataset.extras` to have W^T W = c I (c the config's, 1 or D / K, verified to 1e-10 max(1, c); a mismatch is refused),
and x and y to be Z W_X^T and Z W_Y^T for them (to 1e-10 relative). c = 1 is `orthonormal_scale = "unit"`, c = D / K is
"variance_matched": the scales are carried into sx2 and sy2 (accepted, not refused; the per-mode c matches the ansatz-free
kernel's, tested). The Gaussian teacher is refused, for which sx2 and sy2 would be off in scale by about m / K. The latent frame
U, s2 is `fct.spectrum.latent_basis`, the measurement's own, so the per-mode theory also refuses symmetric latents (no
mean direction) and rank-deficient Z; the frame is the public `theory_frame(cfg, dataset) -> TheoryFrame(U, s2, min_rel_gap)`, also used by `fct.linear_ring` (`predicted_law`, `angle_marks`); for centred data (`data.center`, Z mean-free to rounding in float64) it is the eigenbasis of X X^T (= that of Z Z^T, checked), s2 descending, each u_k signed so that the latent of largest overlap is positive, and refused when two singular values coincide (relative gap below 1e-8: the frame would be arbitrary). `min_rel_gap` (also `Prediction.min_rel_gap`) is the smallest relative gap between consecutive singular values (3.5% median at P = 256, K = 3, isotropic): labelled modes within a near-degenerate span are seed-specific and not comparable across seeds; the presets draw the latents on [0, 1]. `ansatz_free_kernel` uses the actual Gram matrices and holds for any teacher: it is
solved by Newton (finite-difference Jacobian, steps halved until admissible and descending) on the subspace spanned by the
data and set to the prior value delta + sigma_0^2 lam_bar on its complement, which is exact. Each per-frequency covariance
is evaluated as S (I + S T S)^{-1} S with S = (lam_q A + sig2 I)^{1/2} from one eigendecomposition of A, the form that
stays finite at sig2 = 0.

`latent_basis`, `half_power_q` and `autocorrelation` are `fct.spectrum`'s (unitary DFT, FFT order, column k - 1 of U is
u_k, signed so that 1^T u_k >= 0); `predicted_summary` keeps q_half, which `spectrum_summary` leaves out because one
record of a map is not a mean spectrum, while a prediction is.

## tuning.py, exp_report.py and the phase-transition figures

Experiment-independent helpers for the phase-transition notebook; all pure functions on plain inputs.

- `tuning.tuning_curves(rates (P,N), factors (P,K), n_bins) -> TuningCurves(mean, sem, centres, count)`: mean rate per neuron in the bins of each latent, other latents marginalised. The bins are exactly the MIR's (`modularity.factor_labels` per latent): a floating latent is rank-binned into `n_bins` (equal-count when its values are distinct; ties share a bin), an integer latent is categorical with one bin per level and its `centres` are the level values. Arrays are as wide as the largest latent's bin count; an empty or padded bin is NaN, as is the SEM of a bin with fewer than 2 samples. `factors` is one tensor, so a call is all-categorical (integer dtype) or all-float; integer factors cast to float are rank-binned with interior empty bins, so pass them as integers. `mean`/`sem` are `(N,K,B)`, `centres`/`count` `(K,B)`. The SEM uses sums of squares about each neuron's global mean so a large rate offset does not cancel it to 0.
- `tuning.select_neurons(mir_per_neuron, n, order, seed)`: `order` in `random` (seeded), `mir_ascending`, `mir_descending`; `n` outside `1..N`, unknown order or NaN is an error.
- `modularity.neuron_mir(r, K)`: per-neuron `(r - 1/K)/(1 - 1/K)` from `LayerMIR.r`; `mir` is its mean.
- `exp_report.mir_matrix(records: Iterable[MirRecord], lambda_r_values, lambda_w_values, n_layers) -> (n_layers, n_r, n_w)`, `MirRecord(lambda_r, lambda_w, layer, mir)` with 0-based integer layers; NaN where missing (a layer without records is a NaN plane). Duplicate cells, lambdas off the axis values (matched to rtol 1e-9), layers outside `[0, n_layers)`, non-finite MIR, near-duplicate grid values and empty input raise.
- `draw` figures: see the draw.py block above. The lambda axes of `fig_mir_matrix` and `fig_mir_vs_ratio` must be positive (log scale).

## exp_view.py and the phase-transition notebook

`fct/exp_view.py` wires an experiment ROOT to the helpers above; `notebooks/build_phase_transition.py` builds `phase_transition.ipynb` (source only; executed copies go to the ignored `tmp/`). It needs an experiment with the four axes `net.L`, `net.phi`, `train.rate_lambda`, `train.weight_lambda` (the `lambda_exp` preset); `report.load_results` supplies the results, so a partial setting is read from its latest checkpoint and is *provisional*.

- Pure: `snap_to_axis(value, candidates, log=False) -> Snapped(requested, value, exact)` (the nearest candidate, the first of two equally near; `log=True` measures distance in log10 and needs everything positive). `axis_values(results)` gives each axis's values (numbers ascending, names in index order). `choose_setting(results, L, phi, lambda_r, lambda_w) -> Choice(result, snapped)`: L snapped linearly, lambdas on a log scale, `phi` must match exactly (ValueError listing the activations); LookupError if the experiment has more axes than these four. `snap_text(choice)` says what was selected and which values moved.
- `exp_selection(results, depth, phi, kind) -> ExpSelection(records, lambda_r_values, lambda_w_values, n_layers, provisional, n_settings)`: `MirRecord`s of the settings with that depth and activation, `kind` in `raw` / `corrected` (history keys `monitor_mir` / `monitor_mir_corrected`, last monitor call). The lambda values are all the axis values, so a setting with no MIR yet is a NaN cell in `mir_matrix`; a partial setting with a monitor call is a record and listed in `provisional`; a done setting without monitor entries, or a history with the wrong number of layers, raises.
- `layer_rates(net, x, layer)`: phi(H) of one hidden layer (the rates the MIR is computed on, not H). `factor_matrix(factors)`: (P, K) latents, ValueError for a mix of integer and floating ones. `neuron_mir_values(rates, factors, groups, n_bins, kind, n_shuffles, seed)`: per-neuron MIR (`modularity.neuron_mir`), whose mean is the layer MIR the monitor records (with the same bins, shuffles and seed). `tuning_view(net, dataset, layer, n_bins, kind, n_shuffles, seed) -> TuningView(curves, neuron_mir, member_mi, raw_mi, null_mi, latent_names)`.
- I/O: `load_setting_data(root, result) -> SettingData(net, dataset, cfg, epoch)` (`epoch` of the checkpoint actually read, used in the provisional label): final.pt for a done setting, the latest checkpoint for a partial one, ValueError for one with no data; CPU, nothing written.
- Items for a notebook cell (a list of markdown strings and figures for `report.show`): `tuning_items(root, choice, layer, n_neurons, order, seed, kind)` (0-based `layer`; a setting without data gives one message and no figure), `matrix_items(results, depth, phi, kind)` (`draw.fig_mir_matrix`), `ratio_items(results, depth, phi, kind)` (`draw.fig_mir_vs_ratio`; lambda ratio from the axis values as they are). Figures from a provisional setting carry "provisional" in their title; with no MIR in any network yet the matrix and scatter items are one message.

Notebook cells, in order: parameter cell (`ROOT`), setup (loads `RESULTS`), selector (`L`, `PHI`, `LAMBDA_R`, `LAMBDA_W`, `MIR_KIND`), the one-setting plot suite (`report.setting_items`: loss curves, example outputs, MIR over training), tuning (`N_PLOT_NEURONS`, `PLOT_LAYER` counted from 1, `NEURON_ORDER`, `NEURON_SEED`), the matrix and the scatter (`GLOBAL_L`, `GLOBAL_PHI`, by default the chosen setting's). Tuning curves use the rates phi(H), not H.

Limits: the viewer needs positive lambdas. Axes containing lambda = 0 cannot be snapped on a log scale (`snap_to_axis` raises) and the figures use log axes. A request outside the axis values snaps to the nearest endpoint, and the only signal is the "snapped to" line of `snap_text`. The global prose counts settings with no MIR yet apart from stale (other config) or unreadable ones, which it names with their lambdas and reason, and lists the provisional cells by their lambdas. `ExpSelection.unusable` holds the latter.

## exemplar.py and the exemplar notebook

`notebooks/build_exemplar.py` builds `exemplar.ipynb` (source only; executed copies go to the ignored `tmp/`): one linear-teacher run, trained with SGLD (or Adam), then the mean-field solve of the same problem with live diagnostics. `fct/exemplar.py` holds all the logic; the cells set variables and call it and `fct.draw`.

- `exemplar_config(*, P, m, k, N, L, phi, g, data_seed, net_seed, weight_lambda, rate_lambda, optimizer, beta, lr, n_epochs, train_seed) -> Config`: a thin wrapper over `spatial_view.make_config` (no spatial prior, CPU, float64; log and checkpoint intervals as there) that adds the `meanfield` section: `n_points = P` (all points are solved); every other constant follows the network (`fct.meanfield.network_constants`). `with_solver(cfg, **solver_fields)` sets `SolverConfig` fields (unknown ones raise).
- Why the solver's defaults follow the network: SGLD at `beta` samples `exp(-beta L)`, and the loss prior `weight_lambda / (2 beta) ||theta||^2` makes each (standard-normal-parametrised) weight have variance `1 / weight_lambda` for every `beta` (pinned by a test per `beta`: weights in directions the data does not span have that variance), the readout's Gaussian likelihood gives the ridge `alpha = weight_lambda P d_out / beta`, the rate penalty `rate_lambda / (2 beta) sum phi^2` is the tilt `rate_lambda`, and, the solver's kernels being unscaled (`Sigma = prior_scale Phi0`), the data-term prefactor is `learning_prefactor = 1 / (2 prior_scale) = weight_lambda / 2`. A test checks `run_meanfield`'s defaults against `network_constants` for several `beta` and for Adam. An exact Gibbs / closed-form check found the fixed point near the net's kernel scale only with this prefactor (at c = 0.5 the single-site precision is non-normalisable near it).
- Cache layout under CACHE_ROOT: `exemplar-<section_hash(data, net, train)>/{data, train, config.json}` and, inside it, `solve-<section_hash(data, net, train, meanfield)>/meanfield/` (`exemplar_dirs`). A solver setting therefore re-solves without retraining. `train_exemplar(cfg, cache_root, log) -> spatial_view.TrainRun` (via `spatial_view.train_in`, which `train_run` shares) and `solve_exemplar(cfg, dataset, net, cache_root, plot_every, show, log, on_failure) -> SolveResult` go through `train_from_config` / `run_meanfield`, so both resume from checkpoints and reload finished work. `on_failure` is called before an exception from the solve propagates (the notebook passes `LiveView.flush`).
- Live view: `live_figures(snapshot)` is `[fig_layer_kernels({Φ, Φ̂}), fig_solver_health, fig_sampler_health]` (layers counted from 1 in all three); `live_plotter(every, show)` is an `on_outer` callback that calls `show(figures)` at outer steps 0, every, 2 every, ...; `solve_exemplar` calls `show` once more with the finished solve's figures (a loaded final.pt runs no steps). Plotting time is charged to the history's `time`. `LiveView(tail)` is the notebook edge: `show` does `clear_output(wait=True)`, displays and closes the figures, then reprints its last `tail` log lines (`log` collects them, `flush` prints them), because clearing empties the whole cell output. IPython is imported lazily; the clear / display / print functions are injectable.
- `kernel_comparison` (solved Φ_l beside the net's, `draw.fig_kernels` with an own colour scale per panel), `empirical_kernel_figure`, `example_outputs_of(net, dataset)`, `solve_summary(history, sampler, Phi=None, net_Phi=None)` (markdown computed from the solve: first and last fixed-point residual of Φ̂ with "fell" / "rose", smallest ESS fraction and where, largest eigenvalue and mean diagonal of the solved and the net's kernels, train MSE theory and net, alignment). `cache_root_from_env` lives in `fct.cache` (`$FCT_CACHE_ROOT`), shared with the spatial notebook.

Notebook cells, in order: intro, task and net (the `parameters` cell: `CACHE_ROOT`, `P`, `M_IN`, `K_LATENTS`, `DATA_SEED`, `N`, `L`, `PHI`, `G`, `NET_SEED`, `PRIOR_COEFF`, `RATE_LAMBDA`), training settings (`OPTIMIZER`, `BETA`, `LR`, `N_EPOCHS`, `TRAIN_SEED`), setup, train, loss / outputs / empirical kernels, solver settings (`SAMPLER`, `INIT`, `N_OUTER_HMC`, `N_OUTER_IMPORTANCE`, `PLOT_EVERY`, `SOLVER_SEED`, `SOLVE_LOG_INT`; HMC: `N_CHAINS`, `WARMUP_TRANS`, `N_TRANS`, `N_TRANS_OUTER`; importance: `N_IMPORTANCE_SAMPLES`; only the chosen sampler's are passed), the live solve and its printed summary, the kernel comparison. The builder reuses `build_spatial.build_main`, `set_parameters` (rewrites one-line `NAME = value` assignments; a name not assigned exactly once is an error) and `execute_notebook`, which is how the tests run it tiny with each sampler.

Default sizes (P = 20, m = 6, k = 2, N = 128, L = 1, tanh, beta = 10, 10000 SGLD epochs; HMC 512 chains, 5 / 10 transitions per run, 80 outer steps; importance sampling 80) run the whole notebook in about 45 s on a CPU. Measured with the step-controlled solver at these defaults (seed 0, `init = "net"`): every solve finishes under the tilt tripwire with the inner loop converged at every outer step. HMC: the Stein fixed-point residual of Φ̂ is 0.33 at step 0 and 0.91 at step 1 (the inner loop takes 13 steps to fit the tilt to the net's kernel), then 0.05 to 0.31, and 0.06 to 0.20 over the last 30 steps; the largest over the last three is 0.196, its Monte Carlo floor at 512 chains (3 inner steps rejected for progress in 80 outer steps, no sampler-health backtracks, smallest ESS fraction 0.11; the last layer's Picard residual `picard_resid` 0.03 to 0.07 over the last three). Importance sampling: 0.61 at step 0, at most 0.77, then mostly 0.04 to 0.1 (median 0.07 over the last 30 steps, 3 of them above 0.2, up to 0.42; last three at most 0.092), smallest ESS fraction 0.73. From `init = "lazy"` (HMC): transients up to 1.2 in the first 20 steps, then 0.09 to 0.80 (median 0.20 over the last 30 steps; last three at most 0.392, 12 inner steps rejected). The reference `notebooks/exemplar_reference.py` (a damped Picard iteration Phi <- <psi psi^T> under the Stein target of Phi, 8192 chains, run as `python notebooks/exemplar_reference.py CACHE_ROOT`) puts the fixed point 6.4 % from the net's kernel; the solves end 2.1 % (HMC), 2.7 % (HMC from `lazy`) and 1.6 % (importance) from it, so the agreement is not inherited from the start. Top kernel eigenvalue 4.43 / 4.43 / 4.42 against 4.42 (reference), mean diagonal 0.318 to 0.319 against 0.317. The theory's train MSE (0.108) is that of the mean predictor; one sampled net's is 0.110. Importance sampling draws from the prior, a small-P, mild-tilt tool; here, and at P = 24 (smallest ESS fraction 0.91), it stays far above its floor for 80 outer steps. Under `STEP_CONTROL_LEGACY` with eta_max = 1 the default HMC solve diverges (measured: residual 0.33, 0.49, then 32 at step 2 and 20 to 140 after) and ends in `UnconvergedSolveError` (`docs/issues/solver-inner-step-control.md`).

## spatial_view.py and the spatial-prior notebook

`notebooks/build_spatial.py` builds `spatial.ipynb` (source only; an executed copy goes to the ignored `tmp/`): one linear-teacher run under the spatial weight prior, trained through the normal cache, with the tuning of every neuron laid out by position. The library computes and the notebook draws: `fct/spatial_view.py` has the config, the run and the layout helpers (no plotting), `fct.spatial` the kernels and penalty matrices, `fct.exp_view.tuning_view` the tuning curves and per-neuron MIR, `fct.analyse` the example outputs. Every figure is drawn by a plotting function written out in full (plain matplotlib) in the code cell that shows it, and each such cell is preceded by a markdown cell defining the plotted quantity with an equation; the notebook does not import `fct.draw`. So the figure code exists once, in the notebook, where the reader sees it; its tests (`tests/test_build_spatial.py`) run those functions on synthetic inputs by executing the imports and function definitions of the generated cells. A new figure is one more markdown + code pair in `build_notebook`: settings, then the plotting function, then the call and `plt.show()`.

- Config and run: `population_spec(kind, length_scale, amplitude=1, shape=None, seed=0) -> PopulationSpec`; `make_config(*, P, m, k, N, L, phi, g, data_seed, net_seed, weight_lambda, rate_lambda, optimizer, beta, lr, n_epochs, train_seed, spatial, device, init="standard") -> Config` (task `linear_teacher`, `D_in = m`, `n_latents = k`; `log_int = n_epochs // 50`, `save_int = n_epochs // 4`); `layer_spaces(cfg)` (the L + 1 `LayerSpace`s, `n_out = D_in`); `cache_dir_for(cfg, root) = root / "spatial_<section_hash(data, net, train)>"` (the hash includes the spatial section, so any change of setting is a new directory); `train_run(cfg, root, log) -> TrainRun(cache_dir, dataset, net, history)` writes `config.json`, loads or generates the dataset and calls `train_from_config`, so a finished run is loaded and an interrupted one resumes; `cache_root_from_env()` reads `$FCT_CACHE_ROOT`.
- Layout (pure): `position_order(positions)` argsort around a ring (d = 1 only); `order_weights(W, pos_post, pos_pre) -> OrderedWeights(W, post_order, pre_order)` (rows by post position, columns by pre position; W is (post, pre), so `MLP.U` is (hidden, input)); `panel_grid(positions, n_cols) -> PanelGrid(n_rows, n_cols, cells)` with `cells[u] = (row, col)`: ring order along wrapped rows of `n_cols` for d = 1, the unit's lattice cell for d = 2 (column from x, row from y with y up; positions that do not form a full lattice, such as a random 2-D embedding, raise), d > 2 raises. `empirical_kernels(W) = (W W^T / n_pre, W^T W / n_post)`; `ordered_kernel_comparison(space, W) -> KernelComparison` has the prior and empirical kernels of one layer indexed in the same ring order.
- Figures, each with its plotting function defined in its cell: `plot_layer_prior(space)` per weight layer (K_pre, K_post, every K_ij against torus distance with the profile `wrapped_gaussian_profile`, unit positions; d <= 2), `plot_loss_curves(history, title)` (loss and raw terms, log y), `plot_example_outputs(outputs, title)` (true and predicted output vectors and the pooled R^2 scatter), `plot_kernel_comparison(comparison, space)` (prior K_post / K_pre beside U U^T / m and U^T U / N, ring-sorted; d = 1), `plot_weights_by_position(W, space)` (U sorted by position; d = 1), `plot_tuning_by_position(view, positions, n_cols, bar_width)` (`view` a `TuningView`; bars drawn by the unlisted helper `_draw_information_bars`) (a curve panel and an information bar panel per neuron, placed by `panel_grid`, one curve and one bar per latent, from `exp_view.tuning_view`, so tuning and MIR are computed as in the phase-transition notebook). The kernels shown are weight-prior and weight second-moment kernels over units, not the mean-field Phi over samples of `meanfield.py` (the spatially indexed Phi is the next bullet); the markdown says so.
- Spatially indexed kernels (the paper's eq. kernel-def under the factorised prior): hidden layer l (0-based) is the pre population of `SPACES[l + 1]`, so K^pre = `SPACES[l + 1].pre.K` and K^post = `SPACES[l + 1].post.K` (the next hidden layer, or the output for the last one); psi is `meanfield.readout_activities` (phi(h) on every layer, the paper's eq. kernel-def), computed on the training device and moved to the CPU in float64 where the K live. Helpers defined in the cells and tested: `data_kernels(H, phi, spaces) -> (L, P, P)` and `layer_kernel_pairs(A, spaces, layer, trials) -> (post population, (S, S, n, n) blocks)`. Figures: `plot_data_kernels(A, order, sorted_by)` (one panel per hidden layer, A^(l) (P, P) sorted by `sample_order` on the latent `PHI_SORT_LATENT`, own symmetric scale, title with psi and tr A / P), `plot_trial_latents(factors, trials)` (bars of z_{f mu} of the `PHI_TRIALS` samples `spread_trials(order, S)` picks at evenly spaced ranks of the sorted order), and per hidden layer `plot_spatial_kernel_pairs(pairs, trials, unit_order, title)` (the S x S grid of (n_post, n_post) blocks Phi^{mu nu}_ij, units in `position_order` for d = 1 and index order otherwise, one symmetric colour scale for the grid, an all-zero grid shown on -1..1). The activities psi are those of the held-out test set (`fct.data.get_latent_lattice_dataset`, the 3^k lattice points, so A^(l) is (3^k, 3^k)): the cell's `TEST_DATASET` is made in the train cell, and `sample_order`, the trial picks and the pair grids all read it; the example outputs are drawn from it too: `plot_example_outputs(outputs, title, everything=None)` shows `N_EXAMPLES` test points as panels and, in the scatter, every entry of all 3^k test points with their pooled R^2 (`everything`; the shown examples only if omitted). `plot_data_kernels(A, order, sorted_by, B=None)` draws `fct.spatial.latent_kernel(factors)` = B = Z Z^T / k (P, P) first when given, in the same sample order, so each A^(l) is read against the kernel of a layer linear in the latents. The input kernel Phi^(0) is not drawn.
- Notebook cells: task and network (the `parameters`-tagged cell: `CACHE_ROOT`, `P`, `M_IN`, `K_LATENTS`, `N`, `L`, `PHI`, `G`, seeds, `PRIOR_COEFF`, `RATE_LAMBDA`, `DEVICE`), training (`OPTIMIZER`, `BETA`, `LR`, `N_EPOCHS`, `TRAIN_SEED`), setup (imports), spatial (`D`, `BOX`, `MIN_REL_EIG`, `PARAMETRISATION`, `INIT`, `INPUT`, `HIDDEN`, `OUTPUT`), the eigenvalue-floor and step-size tables (under `PARAMETRISATION = "whitened"`: "not floored: exact prior", stiffness 1, the bound `lr * weight_lambda / (2 beta) < 1`), the prior kernels, train, loss curves, example outputs (`N_EXAMPLES`), first-layer kernels, first-layer weights (both read `first_layer_weights(net)`, the effective `U`, which is `S xi S` under whitening), the data kernels A (`PHI_SORT_LATENT`), the chosen trials (`PHI_TRIALS`), the Phi grids, tuning (`N_BINS`, `N_SHUFFLES`, `MIR_KIND`, `N_COLS`). `build_spatial.set_parameters(nb, values)` rewrites the one-line `NAME = value` assignments (a name not assigned exactly once raises); `execute_notebook(nb, cache_root, overrides)` runs a copy with them set, and the CLI takes them as `--set NAME=literal`.
- Default sizes: 16 hidden units on a ring, 12 inputs, kernel length scale 0.15, `MIN_REL_EIG = 1e-2`, `LR = 1e-2`, `PRIOR_COEFF = 3e-3`, the coefficient of the penalty in the loss; the config cell derives `weight_lambda = 2 * PRIOR_COEFF * beta (beta = 1 for Adam)`, so both optimisers train the same loss). SGLD is rejected unless `lr * weight_lambda / (2 beta) * lambda_max(M_l) < 1` for every layer, with `lambda_max(M_l) = lambda_max(M_post) lambda_max(M_pre)` and `lambda_max(M^p) = 1 / (min_rel_eig * lambda_max(K^p))` (here about 368, so the product is about 0.011), and the library default floor of 1e-6 starts even Adam with a prior term of order 1e9; both optimisers run 2000 epochs in a few seconds on a CPU. SGLD fits the teacher less closely than Adam in the same number of epochs (executed: final train mse 0.198 under SGLD, 0.124 under Adam).
- Limits: kernels and tuning panels cover d <= 2; the weight image and the ring-sorted empirical kernels need d = 1. A hidden-layer panel per neuron gets large for N in the hundreds (the figure height grows with the rows).

## spatial_exp.py and the spatial-experiment notebook

`notebooks/build_spatial_exp.py` builds `spatial_exp.ipynb` (source only; an executed copy goes to the ignored `tmp/`): every figure of the spatial notebook for ONE setting of an already-run spatial experiment, instead of a net the notebook trains itself. Its cells are `build_spatial.py`'s, imported as module constants so the two notebooks cannot drift; only the parameters, the setup, the settings listing and the loader are its own.

- Parameters (the `parameters`-tagged cell): `ROOT` (the experiment ROOT, None reads `$FCT_EXP_ROOT`), `SETTING` (axis values of the setting, e.g. `{"net.N": 256}`, a subset of the experiment's axes that picks one setting), `DEVICE`. The other `--set` parameters are the ones the shared cells assign (`PHI_SORT_LATENT`, `PHI_TRIALS`, `N_EXAMPLES`, `N_BINS`, `N_SHUFFLES`, `MIR_KIND`, `N_COLS`). The experiment must have a spatial section on a linear teacher (`layer_spaces` raises otherwise).
- `fct.spatial_exp` (I/O + wiring, no plotting): `select_setting(root, values, device="cpu") -> ExpSetting(setting, directory, cfg, status)` finds the directory through `fct.exp.find_setting_dir` (values compared as `same_value`, so `8.0` finds `8`); the match is computed over the whole experiment, so values or axes outside it, or matching several settings (run or not), raise `LookupError`, and a setting of the experiment that was never run comes back with status `"missing"`; a run setting's directory is confirmed by `find_setting_dir`. `settings_table` shares its (index, setting, status) rows with `exp status` (`fct.exp.setting_statuses`). The device override is validated by `Config`. `settings_table(root)` is the markdown table (index, every axis, `setting_status`); `load_exp_run(chosen) -> (TrainRun, test Dataset)` loads the trained net, history and training set and builds the 3^k test set, and raises `ValueError` unless the status is `"done"`; the loader sets `PRIOR_COEFF = fct.train.prior_coefficient(cfg.train)` (and `OPTIMIZER`, `BETA`, `LR`, `TRAIN_SEED`) from the setting's config for the shared cells.
- What is drawn from what: the Phi cells (data kernels A^(l) and the latent kernel B, the trial latents, the pair grids) and the example outputs (with R^2 over all 3^k test points) from the test set; the loss curves from the training history; weights, first-layer kernels, tuning and overlaps from the net and the training samples, as in the spatial notebook. The prior kernels and the floor tables need only the config, so they are drawn for any setting of the grid.
- A setting that is not `"done"` (missing, partial or stale) is reported in the loader cell (`NOT_TRAINED`), and every cell that needs the run keeps its plotting function at the top level and runs the rest under `if TRAINED:` (else it repeats the note), via `build_spatial_exp.when_trained`. So a typo fails and an untrained setting reports.
- The net is loaded on `DEVICE` (default CPU); cells bring device tensors to the host through `.detach().cpu()`.

## phase_view.py (the phase_transition experiment, as arrays)

The computation layer of the phase-transition notebook: one setting of a `phase_transition` experiment (an ensemble of B > 1 networks sharing their random embeddings) as the arrays its figures draw. No plotting; only `load_phase_run` reads disk.

- `load_phase_run(root, values, device="cpu") -> PhaseRun(setting, net, history, epoch, spaces, dataset)`: `select_setting` plus the weights of a done setting (`load_trained`) or the latest checkpoint of a partial one (`load_latest_checkpoint`, `epoch` = epochs reached); a missing or stale setting has `net = history = None`, `epoch = 0`, and its training set is generated in memory (nothing is written into a setting never run). `spaces` come from the config alone. `ValueError` for `net.B < 2`.
- `unit_order(positions, sort_dim)`: stable argsort of the units by one coordinate; `ValueError` unless `0 <= sort_dim < d`.
- `random_test_set(data_cfg, train, n_points, seed=None) -> RandomTestSet(dataset, seed)`: `fct.tasks.resample` with `P = n_points`, so the samples are new (latents uniform on [`latent_min`, `latent_max`]) but the teacher maps are the training set's. `ValueError` unless `data_cfg` regenerates the training set exactly, which fixes `P`, `D_in`, `n_latents`, `latent_min`, `latent_max`, `teacher` and `seed`; the message prints them. Default seed is the data seed + `TEST_SEED_OFFSET`, and the seed used is returned. The 3^k latent-lattice set (`get_latent_lattice_dataset`) stays the test set of the A plots.
- Prior factors, per weight layer (`layer_priors(spaces, weight_lambda, n_eig, *, whitened) -> [LayerPrior]`, `whitened` required: the run's `Config.is_whitened`, recorded as `LayerPrior.whitened`): `covariance_factors` = K^post / sqrt(lambda_w), K^pre / sqrt(lambda_w), whose Kronecker product is K^post (x) K^pre / lambda_w, the prior as configured (not what training samples: the penalty floors K's small eigenvalues); `effective_covariance_factors(space, weight_lambda, *, whitened)` = what the networks were trained under: M^-1 / sqrt(lambda_w) on each side under the penalty, product (lambda_w M^post (x) M^pre)^-1 (K floored), and K / sqrt(lambda_w) (S^2, nothing floored) under the whitened parametrisation; the phase-transition notebook labels it floored or exact accordingly; `penalty_factors` = sqrt(lambda_w) M^post, sqrt(lambda_w) M^pre, product lambda_w M^post (x) M^pre (the loss's quadratic form without 1 / 2 beta). lambda_w multiplies the Kronecker product once, so each factor carries its square root (symmetric in post and pre); under `spatial.lambda_max` weight_lambda is 1 and the split is the identity. Spectra: the covariance and effective covariance keep the `n_eig` LARGEST eigenvalues, descending; the penalty keeps the `n_eig` SMALLEST, ascending, because its largest eigenvalues are all the floor value (a flat line; at N 512, lambda_max 0.1 it covers 27-99% of the hidden eigenvalues for d = 4..1). `LayerPrior.floors` gives, per population, `n_floored`, `fraction_floored`, `covariance_floor` and `penalty_ceiling` (on the plotted scale) for drawing the floor line.
- `ensemble_statistics(history) -> EnsembleStatistics(epoch, mean, sem)` for `ENSEMBLE_KEYS` (loss, mse, weight_l2, rate_l2; `weight_l2` is the raw quadratic form, before its loss coefficient): sem = std(ddof=1) / sqrt(B), NaN for B = 1.
- `member_view(net, lattice, test, spaces, n_bins, kind, n_shuffles, seed) -> MemberView(A, info_overlap, rate_overlap, weight_kernels)` for one `MLP`: the notebook's data kernels A^(l) (`spatial_view.data_kernels`, on the lattice set), `information_overlap` and `rate_overlap` of `tuning_view` (on the random test set) and `empirical_kernels` of each weight in (post, pre) orientation. `ensemble_views(net, ...)` maps it over `net.member(b)` with shuffle seed `seed + b`; `average_views` takes the elementwise mean in unit-index space (members share the embedding), after which the units are ordered for display. The averaged overlap is the mean over members of each member's own overlap matrix (a second moment over members; for the corrected MIR the per-member clamping at zero biases it upward), not the overlap of the mean tuning. `random_test_set` raises unless the training set is exactly what `data_cfg` regenerates (compared in memory, so P, D_in, n_latents, latent range and seed all count). `FloorReport.floor` records min_rel_eig times the top eigenvalue of K, the floor the penalty factors report. `load_phase_run` is read-only: a done setting whose dataset file is missing gets its training set generated in memory.
- `ensemble_example_outputs(net, dataset, indices) -> EnsembleExamples`: `y_pred` is (B, n_examples, D_out), one colour per member; `y_true` and `x` are the dataset rows.

## linear_ring.ipynb (a linear-ring setting against the theory)

`notebooks/build_linear_ring.py` builds `linear_ring.ipynb` (source only; executed copies go to the ignored `tmp/`): one setting of a linear-ring experiment (`ROOT`, `SETTING`) and, beside it, `TWIN_SETTING` in `TWIN_ROOT` (default `ROOT`), normally the same point under the other parametrisation. The defaults are `linear_ring_tiny`'s diagonal (settings 0 and 3); for `linear_ring` against `linear_ring_equivalence` give the two ROOTs. Other parameters: `BURN_IN` (start of the relaxation fit, default half the run), `BASE_B` (`{"setting": B0, "twin": B0}`, ints, overriding the base B the budget is computed at; None reads each from its experiment, `recorded_base_B`), `SWEEP_AXIS` (a numeric axis for the band-share figure, default the setting index), `EXACT` / `TWIN_EXACT` (the exact posterior's statistics, in `statistic_list` order, for `regime_accurate`), `SEED` (the bootstrap's).

- The analysis is `fct.linear_ring` (`measure_final`, `measure_relaxation`, `band_share_estimate`); `fct.ring_view` loads (`load_ring_settings`, `load_shown`; `load_ring_theory(run)`, the cached theory-only mean-field solve of the setting, and `mean_field_spectra(run)`, its spectra; `RingRun`'s `final_spectra`, `final_latent`, `relaxation_records` give the record layout), joins (`measure_run`), builds the sweeps (grouped by ROOT and the axes they hold fixed, so a twin in the same ROOT gets its own) and writes the tables; every figure is a `fct.draw` `plot_*` (`plot_ensemble_loss`, `plot_relaxation`, `plot_spectrum`, `plot_share_sweep`, `plot_spectrum_ratio`, `plot_autocorrelation`, `plot_angle_histogram`), drawn one panel per shown setting by `draw.fig_panels`. The last section compares every shown setting with two predictions (`ring_view.theory_tables`, `linear_ring.compare_predictions`): `predicted_spectra` and the finite-gamma mean field, each with its own delta-method SEs, by the experiments' 3-SE rule and the pipeline rule, over the primary statistics and the q = 0 shares; `scripts/ring_ensembles_vs_theory.py ROOT` prints and writes the same tables. Code cells hold library calls only (a test refuses loops, comprehensions and definitions), and the markdown's thresholds are filled in from the library's constants at build time.
- One sample per member: everything is read off the member-averaged final-state spectrum (the last record) with the bootstrap over members; the records before it feed only the relaxation diagnostic. Per-member values are not shown.
- The summary table lists every primary statistic with `disagrees`, the secondary q_1/2 (flagged beyond `Q_HALF_TOLERANCE`) and q = 0 shares, and, at K = 3 only, the hexatic modulus (flagged above `HEXATIC_MAX`); a q_1/2 that cannot be formed (a spectrum rising to Nyquist) is listed unavailable with its reason; the regime column is `regime_accurate` of `EXACT`, else "not assessed". With two settings, `equivalence_table` applies `paths_disagree` and states the number of statistics compared.
- The intro states that `predicted_spectra` is the N -> infinity mean-field limit and that the whitened lr's bias on mode 1 exceeds the accuracy budget at `linear_ring`'s base point; the numbers are quoted from each experiment's description (`regime_sentences`), or from its preset's when `exp init` replaced the description with a note of overrides (`regime_markdown`).
- It calls none of the MIR readers (they refuse spectrum experiments), only `fct.report.exp_root_from_env`, and of `fct.phase_view` only `ensemble_statistics` (its prior figures label the penalty's factors, which a whitened run does not train with).
- An untrained setting is reported in the loader and left out of the figures; with no trained setting every later cell says so (`when_trained`).
- `tests/test_build_linear_ring.py` executes it (marked slow) on `linear_ring_tiny` at B = 32 trained through the CLI: both settings side by side, one setting swept along `train.lr`, both swept along `train.lr` (one sweep each), a K = 3 ring at B = 16 (the angle histogram and hexatic row), and an untrained setting.

## phase_transition_exp.ipynb (the phase_transition experiment, drawn)

`notebooks/build_phase_transition_exp.py` builds `phase_transition_exp.ipynb` (source only; executed copies go to the ignored `tmp/`): the figures of `spatial_exp.ipynb` for one setting of a `phase_transition` experiment, over the `fct.phase_view` arrays. Parameters: `ROOT`, `SETTING`, `MEMBER`, `SORT_DIM`, `P_TEST`, `N_EIG`, `N_NEURONS`, `DEVICE` (plus `N_BINS`, `N_SHUFFLES`, `MIR_KIND`, `N_COLS`, `N_EXAMPLES`, `PHI_SORT_LATENT`). The data-kernel figure's functions (`sample_order`, `plot_data_kernels`) and the information-bar helper of the tuning figure are taken verbatim from `build_spatial.py` cells (`function_source`); the other plotting functions are the notebook's own.

- The loader validates `MEMBER` (0..B-1) and builds a `unit_order` for every population from `SORT_DIM` before any figure, so a bad `SORT_DIM` raises (`sort_dim must lie in ...`) even for a setting never run. Every position-sorted view uses these orders; there is no `position_order`, since for d > 1 a coordinate is not a ring position.
- A setting with weights (`done`, or `partial` from its latest checkpoint, labelled provisional) is trained; otherwise the cells needing the net are guarded by `when_trained` and only the prior is drawn (matrices and spectra). This differs from `spatial_exp`, which treats `partial` as untrained.
- The lattice (`latent_lattice_dataset`, pure) feeds A and the example outputs; the random test set (`random_test_set(..., P_TEST)`) feeds `ensemble_views` and the tuning figure, and member b's tuning uses shuffle seed `seed + b`, as in `ensemble_views`.
- Prior figures: per weight layer, a 2 x 3 matrix figure (pre/post rows; covariance, effective covariance, penalty columns) and a 2 x 2 spectra figure (covariance and effective covariance largest-first with the floor line; penalty smallest-first with its ceiling line). Non-positive round-off eigenvalues of K are not drawn on the log axis.
- Example outputs raise if B exceeds the colours of matplotlib's default cycle (10).
- Sorted unit-by-unit matrices (prior factors, weight kernels) go through one helper, `draw_sorted_matrix`: it checks the order is a permutation of the units, draws antialiased on a diverging scale centred at 0, and ticks both axes with the units' coordinate along `SORT_DIM`; `plot_overlaps` uses the same checks and ticks. Colour scales: covariance and effective covariance share one per row, the penalty has its own; in the kernel figure the prior has its own and member and average share one per row; the member and average overlap figures share their scales.
- Every figure title of a `partial` setting ends with `[PROVISIONAL: checkpoint at epoch E of N]` (`STATUS_TAG`).
- The example panels draw `N_OUTPUT_DIMS` evenly spaced output dimensions (the R^2 scatter uses all); `NEURON_PICK` is `"first"` or `"spread"`. The member's tuning view is recomputed in the notebook (same seed as `ensemble_views` gives that member), since `MemberView` keeps only the overlaps.
- `tests/test_build_phase_transition_exp.py` runs the notebook's cells in process (`Session`) and compares the arrays in the drawn figures with `phase_view` computed independently (member vs average, per-population orders, the tuning member), on an experiment where coordinates 0 and 1 and the input and output populations give different orders.

## linear_variants_view.py and linear_variants.ipynb (the linear-teacher variants)

`notebooks/build_linear_variants.py ROOT [--out PATH]` builds and executes `linear_variants.ipynb` for one ROOT of the `linear_variants_finite` or `linear_variants_extensive` preset (a regime: `regime_of` is "extensive" when exp.json has a `large_data` block). The source is `notebooks/linear_variants.ipynb`; the PI's runs are executed into `tmp/` (about 3.5 MB each at `figure.dpi` 72, local only); the executed runs are kept in `tmp/notebooks_executed/linear_variants_{finite,extensive}.*.ipynb` (`scripts/linear_variants_summary.py` and `summary_rows_of_notebook` need an executed copy and say so on an output-free one); `notebooks/linear_variants_finite.ipynb` and `notebooks/linear_variants_extensive.ipynb` are their output-free sources with the run's `ROOT` line. For each task, (i) to (iii) (`task_label`, from the data config: refused if it is none of them), six sections: 1 solved, 2 tuning, 3 kernels, 4 commutator, 5 general mean field against the samples, 6 ansatz against the general solve; then a summary table of every setting (`summary_row`). Parameters: `ROOT`, `DEVICE`, `RTOL` (span gap), `N_BINS`, `N_SHUFFLES`, `N_HELD_OUT` (2048), `N_KERNEL_POINTS`, `N_SCATTER`, `N_OUTPUT_DIMS`, `N_EXAMPLE_UNITS`, `SEED`. The summary cell also displays its rows as JSON (`summary_json`, MIME `SUMMARY_MIME`); `scripts/linear_variants_summary.py NOTEBOOK OUT.csv` reads them back (`summary_rows_of_notebook`) and writes the CSV (`docs/results/linear_variants_2026-11/`), so the CSV is the notebook's numbers by construction, and `--report FINITE.csv EXTENSIVE.csv` prints the ranges, counts and test statistics the results report quotes.

- Settings: `variant_settings(root)` over `fct.large_data_view.experiment_settings` (any experiment; N, P, D from `setting_config`, so the linked axes `"net.N+train.lr"` and the five-field task axis are read correctly). `_check_model` refuses L != 1, phi != id, B < 3.
- **The data frame.** X = U S Vᵀ (thin SVD, rank by max(P, D) eps s_max with the run dtype's eps; `Frame.residual` the part left out, 3e-8 on the float32 runs). A linear bias-free net's features and outputs on any teacher input x are x V F and x V G with F, G the net on the r inputs Vᵀ (`net_on_frame`); Φ = U Φ_r Uᵀ, Φ_r = S F Fᵀ S / N exactly. `check_linear` verifies net(X) = X V G on the first sample. Each sample is stored as Φ_r (B, S, r, r) and G (B, S, r, D_out), with F at the last sample and at the initial state: `setting_reduction` caches them, and the frame itself, in SETTING/analysis/linear_variants.pt (key: train hash, schedule, `VIEW_DEFINITION`, dtype; `fct.large_data_view.cached`). This is the only file the view writes. The extensive N = 1024 setting (808 samples of 64 MB) reduces in about 2 minutes on the CPU.
- 1: `sample_mse` (every sample, from the r x r Gram of X V), `posterior_mean_mse` = `debiased_square_distance` of the chain-mean outputs (the between-chain variance of the mean subtracted, leave-one-chain-out jackknife SE; conservative where the noise dominates), `ErrorSummary.solved` = posterior mean's held-out mse below the training-mean baseline (`fct.large_data_view.baseline_of`). The held-out set is `N_HELD_OUT` fresh latents through the same teacher, centred with the training mean.
- 2: a linear unit's tuning is its latent direction r (rate = z · r, `latent_directions`), summarised by `axis_alignment`; `chain_tuning` adds `fct.modularity.layer_mir_report`, the raw MI, the preferred latent and the `block_contrast` of `rate_overlap` and `information_overlap`; every measure is taken at the last sample and at the initial state (a prior draw), the reference: random linear mixtures already score a corrected MIR near 0.6 (pinned by a test). `isotropic_alignment(K)` is the Monte Carlo axis alignment of isotropic directions (0.831 at K = 3, pinned), shown with the tuning table.
- 3: `setting_kernels`, `top_eigh`, `latent_loadings`, `span_groups` (runs of relative gap below `RTOL`), `span_alignment` (pooled, basis-free inside a span) and `mode_alignment` (labelled); `chain_modes` compares each chain's eigenvectors with the mean field's both ways. `fct.linear_ring.latent_angles` is not used (centred latents have no mean direction).
- 4: `fct.large_data.data_spectra` (the commutator in low rank) and `commutator_size`.
- 5, 6: `setting_meanfield` solves with `fct.ansatz_meanfield.compare_bases` on `config_linear_problem` (all P points: `meanfield.n_points` is cleared whatever exp.json records); every solve must converge (`LinearIterationError` propagates, a failed Y = 0 reference raises). `kernel_agreement`: the `RelativeDistance` of the posterior-mean Φ from Φ_mf, on the learned scale, tr Φ / P (with `trace_z`) and the pooled trace per span with SEs over chains, and the part of Φ_mf outside the frame; `predictor_agreement` the `RelativeDistance` of the training outputs from Φ_mf(αI + Φ_mf)⁻¹Y. A `RelativeDistance` holds the raw distance, the noise of the chain mean and the debiased d² with its jackknife SE; it is tested on the d² scale, z = d² / SE(d²) (the delta-method d / SE(d) would be 2 d² / SE(d²) and undefined at d = 0), and its interval is sqrt of d² ± `INTERVAL_SE` SE(d²) clamped at 0. Under the null at B = 8, P(z > 2) is `NULL_TAIL_Z2` (measured by `null_tail`, pinned by a test), below the normal 2.3%. The plots draw a distance consistent with 0 as an open upper-bound marker, never as a zero-width bar. `analyse` composes one setting into an `Analysis` whose mean field is held in the frame (`meanfield_in_frame`).
- Tests: `tests/test_linear_variants_view.py` (known answers on synthetic inputs, task (i)'s commutator 0 and ansatz = general, the I/O layer on the tiny presets checked against `fct.large_data_view.sample_observables`), `tests/test_linear_variants_plots.py`, `tests/test_build_linear_variants.py` (executes the notebook on `linear_variants_finite_tiny`, slow, and reads the CSV back from it).

## toy_view.py, toy_stats.py, toy_report.py and toy.ipynb (the toy experiment)

`notebooks/build_toy.py [ROOT] [--facets JSON] [--out PATH]` (ROOT defaulting like the notebook's) builds and executes `toy.ipynb` for one setting of a `toy` experiment (source only with `--no-execute`; executed copies go to the ignored `tmp/`). Parameter cells, in order: `ROOT` (None: `$FCT_EXP_ROOT`, else `toy-exp/` beside `fct/`, `toy_view.default_root`; `with_root` overwrites the cell), `FACETS` (default `{"spectrum": "two-lambda", "phi": "id"}`; `with_facets` and `--facets` overwrite it), `MEMBER`. Then the setup (choose the setting), the overview of every setting, the load cell, and one markdown + one code cell per section.

- Selection (`toy_view`, pure): the axes `data.toy_sector_dims+data.toy_sector_radii` and `net.phi+train.neg_lambda` are linked, so a FACETS key is a short name (`spectrum`, `phi`), a whole axis, or one field of a linked axis (`net.phi`, `train.neg_lambda`, ...). A value is a short name (`spectrum_name`: "iso" for one sector, else "<M>-d" when the dims differ, "<M>-lambda" when the radii differ, "<M>-sector" otherwise; phi for the activation), matched exactly; a whole value, matched with `same_value`; or, for a numeric field, a number snapped to its nearest value (`exp_view.snap_to_axis`). Requests on one axis intersect: none left is a LookupError, several left too (name one). If two values would share a short name, every value of that axis is named in full (`value_label`). An axis left out takes its first value; `choice_text` says what was snapped or defaulted.
- Loading (`toy_view`, read-only): `load_toy_setting(root, exp, setting) -> ToyData` reads a done setting from final.pt and a partial one (no final.pt) from its latest checkpoint (`train.load_latest_checkpoint`), with the chain samples up to the step of those weights (`read_chain`; later samples of a running job are counted in `left_out`, not read), on the CPU. A partial status with a final.pt beside it is queried again once (a job may finish between the reads); if it stays partial it is an extension pending and is refused. Missing, stale and extension-pending settings raise `NoWeightsError` (a LookupError) carrying the status, which the overview lists. The dataset is read with `cache.load_artefact` against the data hash, never with `data.get_dataset`, which would generate a missing file. `toy_analysis.toy_run(cfg, dataset, net)` builds the `ToyRun` from any net; `load_toy_run` uses it. `load_overview` gives an `OverviewRow` per setting (status, step, `toy_stats.overview_values`: mean and SE over members of fit, q^ ratio and its prediction, off-block mass, anisotropy, mixing, non-negative fraction, negativity, median b / b*).
- Ensemble averages (`toy_stats`): neurons are never averaged by index across members (the neurons' order is arbitrary in every setting; with neg_lambda > 0 the phi = id law is not invariant under h -> R h, the negativity penalty picks the basis). The ensemble tuning is the aligned profile (each neuron along its preferred direction in its dominant sector, phi(n_a t + b), averaged over the sector's neurons, then members) and the population map (mean rate over a member's neurons on a sector's disk: invariant to their order, not to their basis; for phi = id affine in z, the mean loading and bias only; members share S, so it is averaged in the sector basis). How the neurons divide among the sectors is reported three ways (`sector_allocation`): argmax count, nearly pure count (m < 0.1) and the energy participation ratio. The first layer is averaged as the Gram Q~ = (W S)^T (W S) (`gram_mean_sem`), which does not depend on the neurons' order or basis. Tuning maps hold every other sector at 0; a sector with d > 2 is sliced through its first two sector-basis axes (`sector_plane`), with `plane_fraction` reported.
- MIR: the toy runs have no monitor; `toy_stats.chain_mir` computes `modularity.layer_mir_report` (the monitor's bins, shuffles and seed) for every chain sample and member, with the sector groups; with one sector it raises and the section says why.
- Chain drift: `half_drift` is each member's second-half mean minus first-half mean over its samples (middle sample of an odd count left out), mean and SE over members (independent, so the SE is honest).
- Sections (`toy_report`): overview, loss parts, MIR, tuning (one member; `representative_neurons`: per sector the most loaded neurons among those it dominates, then the most mixed), ensemble tuning, data covariance, first layer (member, every member, Gram), sector weights, mixing (with the gauge note per phi), rates and bias (b against b* and b^emp), seeds (`seed_summary` at the end state: between - null, and each member's self-rotation against the Gram-matched reference, read by default (its weights n_a,i^2 on iid uniform directions, mapped so the block's Gram is the member's), the weights-only one and, for comparison only, `gauge_reference`, which also changes the weights; `chain_seed_measures` along the chain; neuron directions of each 2-d sector), chain drift (|mean / SE| against the Student-t quantile with B - 1 dof, `drift_threshold`), T_eff beta (`temperature_windows` over the logged param_msd; windows without a log left out), output against M (`output_agreement`: least-squares affine map of each member's outputs). A partial setting's titles carry "[PARTIAL: step S of N]".
- Tests: `tests/test_toy_stats.py` (synthetic ground truth), `tests/test_toy_view.py` (the selector; loading a done, a partial and a missing setting and the overview on `toy_tiny_root`, writing nothing), `tests/test_toy_report.py` (every section), `tests/test_build_toy.py` (structure, the committed copy, executions marked slow). `toy_tiny_root` (tests/conftest.py) is `toy_tiny` with `save_int=100` trained through the CLI: settings 0 and 3 done, 4 cut at its step-200 checkpoint (final.pt and the step-300 sample removed).
