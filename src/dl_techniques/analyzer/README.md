# `dl_techniques.analyzer`

Post-training diagnostics for trained Keras models. Point it at one or more models (plus optional
test data and training histories) and it produces weight-health, calibration, information-flow,
training-dynamics, spectral (WeightWatcher/SETOL) and diagonal-Fisher metrics, writes a set of figures, and dumps
everything to `analysis_results.json`.

Nothing here changes a model — except `create_smoothed_model`, which returns a new one.

## Quick start

```python
from dl_techniques.analyzer import ModelAnalyzer, AnalysisConfig, DataInput

analyzer = ModelAnalyzer(
    models={"ResNet_v1": model_a, "ConvNext_v2": model_b},   # keys become plot labels
    config=AnalysisConfig(analyze_spectral=True, plot_style="publication"),
    output_dir="results/my_analysis",
    training_history={                                        # optional
        "ResNet_v1": history_a.history,                       # the .history DICT, not the object
        "ConvNext_v2": history_b.history,
    },
)

results = analyzer.analyze(DataInput(x_data=x_test, y_data=y_test))

print(results.spectral_analysis[["name", "alpha", "learning_phase", "stable_rank"]])
print(analyzer.get_summary_statistics())
```

`analyze(data=None)` is legal — it just skips calibration and information flow.

## API

| Symbol | Notes |
|---|---|
| `ModelAnalyzer(models, config=None, output_dir=None, training_history=None, fisher_signal=None)` | `models` must be non-empty (`ValueError` otherwise). `output_dir=None` creates `analysis_<YYYYmmdd_HHMMSS>/` in the cwd. `fisher_signal` is a `FisherSignal` (reward / teacher / nu callables) for the Fisher gradient arm; it is not a config field because `save_results` serializes every public config field |
| `.analyze(data=None, analysis_types=None)` | returns `AnalysisResults`; also writes figures and `analysis_results.json` |
| `.get_summary_statistics()` | dict keyed by analysis **category** — `n_models`, `n_multi_input_models`, `multi_input_models`, `analyses_performed`, `model_performance`, `calibration_summary`, `confidence_summary`, `weight_summary`, `training_summary`, `spectral_summary`, `spectral_summary_per_model` — with per-model sub-dicts one level down. `summary[model_name]` does **not** exist; `summary['calibration_summary'][model_name]` does |
| `with ModelAnalyzer(...) as analyzer:` | on exit, calls `config.restore_plotting_style()`; the only shipped caller of it. Without the `with`, the global matplotlib style stays applied |
| `.create_pareto_analysis(save_plot=True)` | needs ≥ `config.pareto_analysis_threshold` (2) models |
| `.create_smoothed_model(model_name, method='detX', percent=0.8, save_path=None)` | SVD truncation; requires a prior spectral run |
| `.save_results(filename='analysis_results.json')` | called automatically by `analyze()` |
| `AnalysisConfig` | dataclass of toggles, see below |
| `DataInput(x_data, y_data)` | `NamedTuple`; `.from_tuple((x, y))` and `.from_object(obj)` helpers |
| `AnalysisResults`, `TrainingMetrics` | result containers |
| `FisherAnalyzer`, `FisherVisualizer`, `FisherConfig`, `FisherOutput`, `FisherSignal` | the Fisher analysis, see [Fisher](#fisher-resultsfisher_) |
| `LayerType`, `SmoothingMethod`, `StatusCode`, `MetricNames` | enums / name constants |

`analysis_types` is a set drawn from `{'weights', 'calibration', 'information_flow',
'training_dynamics', 'spectral', 'fisher'}`. `'calibration'`, `'information_flow'` and `'fisher'` require `data` —
asking for them without it raises `ValueError`. When `analysis_types` is omitted the set comes
from the `analyze_*` flags on the config.

`analyze()` accepts a `DataInput`, a plain `(x, y)` tuple, or any object with `x_data` / `y_data`
attributes.

## `AnalysisConfig`

| Field | Default | Notes |
|---|---|---|
| `analyze_weights` / `analyze_calibration` / `analyze_information_flow` / `analyze_training_dynamics` / `analyze_spectral` | all `True` | master toggles |
| `n_samples` | `1000` | cap on samples for data-dependent analyses |
| `weight_layer_types` | `None` (all) | e.g. `['Dense', 'Conv2D']` |
| `analyze_biases` | `False` | |
| `compute_weight_pca` | `True` | |
| `ignore_label` / `max_pixels` | `None` / `100000` | per-pixel (mask) models only, i.e. a single output of rank 4 or more, `(N, H, W, C)` scores against `(N, H, W)` class-index labels; a rank-2 model never reads them and they are absent from its published `config` block. `ignore_label` is the label that marks a pixel with no class: those pixels are dropped before any calibration number, so they move no ECE, Brier or per-class figure; `None` drops nothing and a label outside `[0, C)` then fails calibration loudly. `max_pixels` caps the labelled pixels calibration sees, drawn uniformly without replacement (seeded by `random_state`); measured ECE error against the full pool of 1,000,000 pixels at 100,000: sd 0.0011, worst of 20 draws 0.0026. See [per-pixel outputs](#per-pixel-mask-outputs) |
| `calibration_bins` | `10` | ECE bin count for the pooled top-1 `ece` |
| `per_class_calibration_bins` | `None` (halves `calibration_bins`) | bin count for `per_class_ece` / `per_class_conditional_top1_ece`. It is a DIFFERENT number from `ece` on purpose — a per-class column carries far less mass than the pooled score — so the two published ECEs are not directly comparable. The effective value is recorded per model as `per_class_ece_bins`, and `ece`'s as `ece_bins`. |
| `output_activation` | `None` (infer) | `'softmax'` / `'sigmoid'` / `'logits'`; pins what the head emits instead of inferring it |
| `smooth_training_curves` / `smoothing_window` | `True` / `5` | |
| `spectral_min_evals` / `spectral_max_evals` | `10` / `15000` | `spectral_min_evals` is an **admission gate**: a layer with fewer eigenvalues than this is skipped and never appears in the DataFrame. `spectral_max_evals` is a **truncation cap**, not a gate: a layer above it is still analyzed, via a `svds` decomposition whose `k` is bounded by the cap, and its whole-spectrum columns (`norm`, `stable_rank`, `entropy`, `matrix_rank`, `log_alpha_norm`, the distribution ratios) are NaN with `spectrum_truncated=True` — see [truncated spectra](#truncated-spectra) |
| `spectral_bootstraps` | `50` | `pl_pvalue` resolution; `0` skips the test. **Its cost depends entirely on how much of the spectrum the fit selects as tail**, because each bootstrap refits a synthetic sample of length `n_tail`. Measured at n = 15000: on a genuine power law (`n_tail` = 100%) 50 bootstraps cost **117 s against a 1.57 s alpha fit**, ~75x; on a log-normal spectrum (`n_tail` = 6.7%) 1.3 s, ~0.9x; on a real Marchenko-Pastur weight spectrum (`n_tail` = 1.1%) **0.16 s, about a TENTH of the fit**. A flat "~100x" figure is wrong by roughly 700x in that last case. The alpha fit itself is **quadratic in the number of eigenvalues** — measured 0.018 / 0.213 / 1.61 s at n = 1000 / 5000 / 15000 (3x the data, 7.6x the time). Worst case for one layer at the defaults: **~119 s**, and it needs a spectrum that is power-law all the way down |
| `spectral_concentration_analysis` | `True` | Gini / dominance / participation ratio / `critical_weight_count`. Measured on a square Gaussian Dense layer: 0.70 s at 2048x2048 and 2.88 s at 4096x4096, against 18.0 s for that layer's SVD |
| `spectral_randomize` | `False` | randomized-weight comparison (slow). Now **~5x** what it used to cost: `spectral_n_randomizations` defaults to 5 and each draw runs a fresh full `compute_eigenvalues`, so the SVD is repeated per draw rather than the permutation being averaged over one decomposition |
| `spectral_n_randomizations` | `5` | independent permutations averaged per layer when `spectral_randomize` is on; each one is a full extra `compute_eigenvalues`, so this is a direct multiplier on the randomized-comparison cost |
| `spectral_glorot_fix` | `False` | |
| `spectral_per_layer_diagnostics` | `False` | one power-law fit plot per layer into `spectral_plots/` |
| `analyze_fisher` | `False` | off by default: one eager forward and backward pass per sample. Sub-options are the `fisher_*` fields, documented in the [Fisher section](#fisher-resultsfisher_) |
| `fisher_n_samples` / `fisher_n_responses` / `fisher_n_gradient_prompts` | `100` / `1` / `100` | N_F (inputs the Fisher estimate averages over; the paper's runs use 800), G (responses per prompt in the gradient arm; `>= 2` for `rl` and `opd_pg`) and N_g (gradient-arm prompts, disjoint from the Fisher prompts) |
| `fisher_compute_gradients` / `fisher_signal_type` | `False` / `'rl'` | run the gradient arm; `'rl'`, `'sft'`, `'opd_pg'`, `'opd_full'` or `'none'`. The reward / teacher / nu callables travel in the `fisher_signal` argument of `ModelAnalyzer`, never in the config |
| `fisher_token_level` / `fisher_n_positions_per_response` / `fisher_n_token_pairs_per_position` | `True` / `8` / `8` | token-level arm for sequence models; its cost is one backward per pair |
| `fisher_max_tokens` / `fisher_force_sequence` / `fisher_score_scope` | `512` / `None` / `'response'` | response length cap for sampling AND scoring; `None` infers the sequence path (`True` / `False` force it); `'response_plus_prompt'` also scores the prompt tokens |
| `fisher_batch_size` / `fisher_accumulate_dtype` | `8` / `'float32'` | sampling microbatch only (scoring is one sample per backward); `'float32'` or `'float64'` accumulators |
| `fisher_sampling_temperature` / `fisher_regression_variance` | `1.0` / `None` | the paper always uses 1; sigma^2 of a Gaussian likelihood, which also selects the regression output kind |
| `fisher_selection_percentages` / `fisher_zero_threshold` | `None` (`0.05, 0.1, 0.5, 1, 5`) / `1e-12` | the q grid; coordinates at or below the threshold are Fisher-dead and excluded from recall and retention |
| `fisher_sft_chi2_cap` / `fisher_assert_no_weight_drift` | `1e4` / `True` | chi^2(nu\|\|pi) above which SFT weights are flagged; hash the trainable variables before and after the pass and raise on drift |
| `fisher_persistence_indices` | `None` | ordered model names, initial policy first, for the persistence arm |
| `json_include_fisher_raw` | `False` | emit the per-parameter `fisher_analysis` table and the parameter-sized token-level arrays into the artifact — one row per parameter |
| `plot_style` | `'publication'` | also `'presentation'`, `'draft'`; the preset is applied on top of the seaborn theme, so the three really differ |
| `color_palette` / `fig_width` / `fig_height` / `dpi` | `'deep'` / 12 / 8 / 300 | |
| `save_plots` / `save_format` | `True` / `'png'` | |
| `json_include_per_sample_data` | `False` | per-sample confidence/entropy arrays — bulky |
| `json_include_raw_esds` | `False` | emit `spectral_esds` / `spectral_rand_esds` (the full per-layer eigenvalue spectra) into the artifact — very bulky |
| `max_layers_heatmap` / `max_layers_info_flow` | `12` / `8` | plot truncation |
| `pareto_analysis_threshold` | `2` | minimum models for Pareto plots |
| `prediction_batch_size` | `None` | rows per `model.predict` of the cached predictions (calibration) and of the build call of the information-flow analysis; `None` passes nothing, so Keras' own default of 32 applies. Set it BELOW 32 to bound memory for a large input (32 images of a 224 px `cliffordnet/nano` need about 2.5 GB, 8 need 0.9 GB, measured). It is a batch, not a sample count: a smaller one gives the same function of the same images. It reaches the published `config` block only when it is set, so an artifact of a run that never set it is the artifact it always was. The per-pixel path predicts in its own slices of 16 and does not read it |
| `memory_limit_mb` | `2048` | budget for the activations `InformationFlowAnalyzer` holds at once; `None` is explicitly unbounded. The resulting batch is shared by every model in the run (the minimum over them) — see the information-flow section for why |
| `random_state` | `None` | seeds every stochastic site the analyzer reaches (data subsampling, spectral randomization, the goodness-of-fit bootstrap); `None` is unseeded and NOT reproducible. It does **not** reach `_power_iteration` — see [notes](#notes) |
| `verbose` | `True` | |

`AnalysisConfig.setup_plotting_style()` is called in `ModelAnalyzer.__init__` and forces
`matplotlib.use('Agg')` plus global `rcParams`. It mutates process-global matplotlib state, and
that mutation **outlives the analyzer**.

`AnalysisConfig.restore_plotting_style()` puts the captured `rcParams` back (the backend is
deliberately not restored — `Agg` is a repo-wide headless requirement). It runs on exactly one
shipped path: `ModelAnalyzer.__exit__`. Use the analyzer as a context manager if the surrounding
process plots afterwards —

```python
with ModelAnalyzer(models={"m": model}, config=AnalysisConfig()) as analyzer:
    results = analyzer.analyze(data)
```

— or call `config.restore_plotting_style()` yourself. A plain `ModelAnalyzer(...)` still leaves the
style applied for the rest of the process; that is deliberate, because every visualizer reads the
global state and `create_pareto_analysis` returns a `Figure` the caller may save after the call.

## Output

Written into `output_dir`:

| File | Produced by |
|---|---|
| `analysis_results.json` | always |
| `summary_dashboard.png` | always |
| `weight_learning_journey.png` | `analyze_weights` |
| `confidence_calibration_analysis.png` | `analyze_calibration` |
| `information_flow_analysis.png` | `analyze_information_flow` |
| `training_dynamics.png` | `analyze_training_dynamics` (needs `training_history`) |
| `spectral_summary.png`, `spectral_funnel_diagram.png` | `analyze_spectral` |
| `spectral_plots/*.png` | `spectral_per_layer_diagnostics=True` |
| `trap_plots/*.png` | correlation-trap detection (needs `spectral_randomize=True`) |
| `fisher_distribution.png`, `fisher_top_coordinates.png`, `fisher_variable_summary.png` | `analyze_fisher` |
| `fisher_vs_gradient.png`, `fisher_gradient_recall.png` | `analyze_fisher` with `fisher_compute_gradients` |
| `fisher_token_level.png` | `analyze_fisher` on a sequence model with `fisher_token_level` |
| `fisher_persistence.png` | `analyze_fisher` with `fisher_persistence_indices` |
| `pareto_analysis.png` | `create_pareto_analysis()` |

Everything above is written only when `config.save_plots` is `True`. A figure that fails to render
is **not** an exception: `_save_figure` catches it and logs
`ERROR ... Could not save figure <name>: <reason>`, so the run completes with that one file
missing. Check the log, not the exit status, before concluding a figure is unsupported. One such
failure was real and is fixed: with exactly two models the weight-PCA similarity panel had a zero
second-component spread, `set_aspect('equal', adjustable='box')` collapsed the axes box to zero
height, and `savefig` raised `LinAlgError: Singular matrix` — losing the whole dashboard, not just
that panel (see `D-033`).

## Metrics

### Calibration (`results.calibration_metrics`, `results.confidence_metrics`)

| Key | Meaning | Ideal |
|---|---|---|
| `ece` | expected calibration error over `calibration_bins` bins | 0 |
| `brier_score` | MSE between predicted probabilities and one-hot labels | 0 |
| `per_class_ece` | **classwise ECE** (Kull et al. 2019): class `c`'s probability COLUMN over ALL samples against the indicator `y_true == c` | 0 |
| `per_class_conditional_top1_ece` | the legacy quantity under an honest name: top-1 ECE over only the samples whose true label is `c` | 0 |
| `mean_entropy`, `std_entropy`, `median_entropy`, `min_entropy`, `max_entropy` | Shannon entropy of the predictive distribution (in `results.confidence_metrics`). **Absent entirely for a multi-label head** | context-dependent |
| `max_probability`, `margin`, `gini_coefficient`, `simpson_index` | per-sample confidence arrays (in `results.confidence_metrics`). The single-label ones are NaN for a multi-label head | — |
| `multilabel` | `True` when the head was detected as an independent per-label (sigmoid) output. Records which convention produced the numbers above | — |

`mean_confidence` is not stored on the results object; it is computed in
`get_summary_statistics()`.

> **A single sigmoid unit `(N, 1)` is a binary classifier.** `CalibrationAnalyzer` expands it to
> `[1 - p, p]` and reads `y_true` (1-D or `(N, 1)`, values 0/1) as the class index, so `ece`, the
> reliability diagram, `per_class_ece` and the entropy are the ordinary top-1 ones, with
> `multilabel: False`. It used to be routed to the multi-label path and the model was skipped
> (`ValueError` for a 1-D `y_true`, `IndexError` for an `(N, 1)` one). Only a head with two or more
> sigmoid columns is multi-label.

> **`brier_score`'s CONVENTION now depends on the head.** For a softmax head it is unchanged:
> multiclass, `mean(sum_c (p_c - o_c)^2)`, on a `[0, 2]` scale. For a **multi-label (sigmoid)
> head** it is the per-label form, `mean` over all `N·K` entries, on a `[0, 1]` scale. The two
> are not comparable: the multiclass convention *sums* over classes and inflates a multi-label
> score by exactly `K` — **MEASURED 3.0x on a 3-label probe**. An artifact written before this
> change carries the multiclass number under the same key for a sigmoid head.

> **A sigmoid multi-label head gets DIFFERENT metrics, not the same ones mis-scored.**
> `ModelAnalyzer` already distinguishes a sigmoid head from a softmax one (rows in `[0,1]`
> that do not sum to 1) and `calibration_metrics.is_multilabel_output` re-derives it from the
> same row-sum test, so the two cannot disagree. For such a head:
>
> - `ece` is `None` and **no reliability diagram is produced**: "was the single top class
>   right" is not a calibration question when there is no single correct class.
> - `per_class_conditional_top1_ece` is `None` per class, not a fabricated `0.0`.
> - the single-label confidence quantities (`max_probability`, `margin`, entropy) are `NaN`
>   or absent. Over independent sigmoids `-Σ p log p` is not a Shannon entropy and its
>   maximum is not `log K`.
> - `per_class_ece` **is** still computed, and is the right metric here: each column is an
>   independent probability against its own 0/1 indicator.
>
> Set `config.output_activation` explicitly if the row-sum inference is wrong for your head. A
> multi-hot **target** whose rows do not each sum to 1 is rejected with a clear error rather
> than argmaxed — a multi-hot row has no single correct class, so a top-1 reduction would
> silently invent one.

> **`gini_coefficient` is misnamed, and the wrong name is kept for compatibility.** The
> quantity is `1 - Σ p²`, which is the **Simpson index** (Gini *impurity*). The Gini *coefficient*
> is a Lorenz-curve quantity — the relative mean difference — and is a different number. The old
> key is published unchanged so no stored artifact breaks; the accurate name `simpson_index`
> carries the same values alongside it.

> **`per_class_ece` CHANGED MEANING and kept its name.** It used to be the masked top-1 ECE now
> published as `per_class_conditional_top1_ece`. That quantity is blind to the whole off-diagonal
> and reports `0.0` for a class the model never predicts, however wrong that class's column is —
> measured `per_class_ece[2]` moving `0.0 -> 0.30000` on exactly such a case. A stored
> `analysis_results.json` written before this change therefore carries a DIFFERENT quantity under
> the same key. Every artifact now stamps `schema_version` and `analyzer_version` at its top level;
> compare those before diffing two runs. Artifacts with no `schema_version` predate the change.

> **`compute_brier_score_decomposition`'s `brier_score` ALSO changed meaning and kept its name.**
> This is the public diagnostic function, not the `brier_score` in the table above — that one comes
> from `compute_brier_score` and is UNCHANGED (multiclass, `mean(sum_c (p_c - o_c)^2)`). The
> decomposition's returned `brier_score` used to be that same multiclass score; it is now the
> BINARY Brier score of the top-1 correctness forecast, because Murphy's
> `BS = Reliability - Resolution + Uncertainty` identity can only hold in ONE outcome space and the
> bin statistics are top-1 (see `calibration_metrics.compute_brier_score_decomposition`'s D-014
> anchor). On that function's own docstring example the two differ by 2x: binned top-1 `0.0725`
> (raw top-1 `0.075`) against multiclass `0.15`. If you were reading the decomposition's
> `brier_score` as the multiclass score, call `compute_brier_score` instead.

### Per-pixel (mask) outputs

A model whose single output has rank 4 or more, `(N, H, W, C)`, is scored per pixel. A subclassed
model has no static `output_shape`; its rank is read from one real call on the first image
(`ModelAnalyzer.outputs_per_pixel(model, sample=...)`). `ModelAnalyzer`
predicts 16 images at a time, drops the pixels whose label equals `AnalysisConfig.ignore_label`,
keeps `max_pixels` of the rest by a uniform draw without replacement, decides ONCE from every pixel of
every batch whether the model emits logits, softmax or sigmoid (the rank-2 rule, on all the data; a
first batch that happens to lie inside `[0, 1]` cannot decide for the rest), softmaxes the kept logits,
and hands the calibration analyzer a rank-2 cache: `(P, C)`
probabilities and `(P,)` labels. A 16-bit output (`mixed_float16`, `mixed_bfloat16`) is read in
`float32`, and a 16-bit softmax, whose rows sum to 1 only within a few epsilons of its dtype, is
renormalised in `float32` (this also applies to rank-2 models); a `float32` model's numbers are
untouched. A single-channel output `(N, H, W, 1)` is a binary mask: `[1 - p, p]` per pixel, `p` the
sigmoid of a logit or the probability itself. Labels are class indices of shape `(N, H, W)` (a trailing axis of
1 is squeezed); anything else, a one-hot mask included, raises a `ValueError` naming the shapes of the
whole arrays and the model is left out of calibration. Each model's `calibration_metrics` entry gains
`pixels_total`, `pixels_void` and `pixels_used`. Memory stays at `O(max_pixels * C)` however many
images there are.

Measured on a 128x128 `convunext` tiny, 21 classes, 200 images: the full-array path before this
held 3.6 GB and rising; this path peaks at about 2.0 GB. `effective_rank` in information flow is
`min(batch, ...)` for every layer of a mask model (and of a rank-2 model's convolutional layers),
so read it as a batch-size-bound number there; the train API passes `memory_limit_mb=256` for such
models (3.6 GB and 30 s against 12.3 GB and 103 s at the default 2048). Weights, spectral and
training-dynamics analyses read no labels and are unchanged. `model_metrics` is `model.evaluate`,
so it inherits the compile: use a loss with `ignore_class` and a void-aware metric, since a stock
`SparseCategoricalAccuracy` scores a void pixel as wrong and a stock `MeanIoU` raises on it.

A calibration that raises is still isolated (one model never aborts the run), but it is no longer
silent downstream: the dashboard prints `n/a` for a missing ECE / Brier instead of `0.000`.

### Analyses that left no result

`AnalysisResults.analysis_failures` maps analysis (`weights`, `calibration`, `information_flow`,
`training_dynamics`, `spectral`; `visualizer:<analysis>` or `visualizer:summary` for a figure; `analysis`
for a failure before any analyzer ran) to model (or `*`) to a reason: `ExcType: message` where an analyzer
swallowed an exception, a sentence where it ran and produced nothing (spectral on a model whose layers all
have fewer than `spectral_min_evals` eigenvalues says so). `analyze()` runs each analyzer and each figure in
isolation and writes `analysis_results.json` before the first figure, so a figure that crashed loses no
number. An analyzer that raised still raises out of `analyze()`, after everything else has run and been
written (the first exception is re-raised). The saved file gains an `analysis_failures` object only when
something is in it, so the file of a clean run is unchanged.

### Representation geometry and grokking (standalone, `analyzer/representation_metrics.py`)

Not produced by `ModelAnalyzer`; import the functions directly. They implement the measurements of the harmonic-loss paper (arXiv:2502.01628) and apply to any model's embeddings or accuracy curves.

| Function | Measures |
|---|---|
| `explained_variance_ratios`, `cumulative_explained_variance`, `top_k_explained_variance` | Compression: PCA variance per component, cumulative, and the first-`k` share (the paper's `EV`) |
| `parallelogram_loss`, `sample_parallelogram_quadruples` | Geometry: `||E_i + E_n - E_j - E_m|| / sigma` in the first two PCs, invariant to embedding scale |
| `partition_silhouette`, `rank_partitions` | How well a label partition (for example subgroup cosets) clusters the embedding |
| `epochs_to_threshold`, `grokking_gap` | Epochs to reach accuracy above a threshold for N consecutive epochs, and the test-minus-train lag |

### Fisher (`results.fisher_*`)

Diagonal **model** Fisher, `F_i = E_x E_{y~pi_theta}[(d_i log pi_theta(y|x))^2]`, after arXiv:2609.36262.
It is objective-independent (no reward, teacher or label enters) and bounds the expected gradient of
any post-training objective: `|g_i| <= sqrt(E[a^2]) * sqrt(F_i)`. It is NOT the empirical Fisher:
`y` is always sampled from the model, never taken from the labels.

```python
config = AnalysisConfig(analyze_fisher=True, fisher_n_samples=200, random_state=0)
analyzer = ModelAnalyzer(models, config, output_dir="results/fisher")
results = analyzer.analyze(DataInput(x_data=x, y_data=y), analysis_types={"fisher"})
results.fisher_outputs["m"].fisher_flat          # F-hat, canonical flat coordinate order
results.fisher_summary_per_model["m"]            # totals, skipped samples, signal_scale, ...
```

| Output | Content |
|---|---|
| `fisher_outputs[m]` | `FisherOutput`: `fisher_flat` (F-hat), `standard_errors`, `param_slices`, `variable_fingerprint`, gradient and token arms |
| `fisher_analysis` | per-parameter DataFrame: `model_name, variable_path, flat_index, fisher_value, standard_error, gradient_value, gradient_rank` (NaN, never 0.0, where an arm did not run) |
| `fisher_summary`, `fisher_summary_per_model` | run-level facts (sample plan and fingerprint, batch size) and per-model summary scalars keyed by `FisherMetricNames`; a model's `status` is `'success'` or `'failed'` (the package-wide `StatusCode` vocabulary), and a failed one carries an `error` message and no numbers; a failed model is also named in `results.analysis_failures['fisher']` |
| `fisher_gradient_recall` | `model -> q -> Recall(q)`; the random baseline is `q` |
| `fisher_token_level` | group-by-position matrices, `real_uniform_ratio` per group, parameter-sized arrays |
| `fisher_persistence` | retention and magnitude ratio per checkpoint and q |

Output kinds, chosen from a probe of the model: softmax or logit classifier (categorical), sigmoid head
(independent Bernoulli), `fisher_regression_variance` set (Gaussian, `y ~ N(f(x), sigma^2)`), integer `(B, L)`
prompts with `(B, L, V)` logits (autoregressive, full-recompute sampling at temperature 1, no top-k/top-p),
or `FisherSignal.output_logprob_fn` + `sampler` for anything else. An ambiguous rank-3 output raises and names
`fisher_force_sequence`; a multi-output model raises and asks for `output_logprob_fn`. Sampling a Gaussian at
its mean would make every score exactly zero, which is why the response is drawn around the mean.

Two estimators, never merged: `fisher_flat` is the **sequence** estimator (mean of the squared SUM of token
scores, no length normalization); `token_fisher_mean` is the **mean-token** estimator (token Fisher averaged
over sampled prefixes, so at a fixed response length `T` it estimates `F / T`). They agree in expectation
(the cross terms of the token scores cancel in expectation, not per sample) but not per sample. Token-level
pairs use the squared gradient of `(z_a - z_b)/sqrt(2)`, which is unbiased for `Var_p[j_i]`; a `(z_a - z_b)/2`
scale would estimate half of it.

Gradient arm (`fisher_compute_gradients`, needs `fisher_signal`): `rl` (`a = r - group mean`, G >= 2),
`opd_pg` (same centering, teacher log-ratio, G >= 2), `opd_full` (`a = sum_t q_t/p_t - 1`) and `sft`. For `sft`
the demonstrations are `y_data` drawn from nu and `g = E_nu[h]`; the importance weight is already inside the
sampling, so it enters only the signal scale (`E_nu[w] - 1 = chi^2(nu||pi)`), and a chi^2 above
`fisher_sft_chi2_cap` is flagged, not fatal. Group-centered `g` carries a factor `(G-1)/G`. Fisher and
gradient prompts are drawn without replacement and are disjoint by construction.

- **Persistence needs one architecture.** `fisher_persistence_indices=[initial, ckpt1, ...]`. Coordinates are
  aligned by a fingerprint over the variable structure with Keras auto-name counters stripped; a mismatch raises.
  Random retention baselines are `q` for the high set and `100 - q` for the low set. Stationarity is measured,
  not assumed.
- **Fisher-dead coordinates** (`F <= fisher_zero_threshold`) are counted and excluded from recall and retention;
  an empty selection set reports NaN.
- **Read-only and eager.** Trainable variables are hashed before and after (`fisher_assert_no_weight_drift`);
  a non-finite score drops that sample (counted in `skipped_samples`), it is never clipped. The pass needs the
  TensorFlow backend and cannot be traced or jit-compiled. TF32 matmul perturbs squared scores; the analyzer warns
  but does not toggle it.
- **Cost.** One backward per sample; token level adds `n_samples * n_positions * pairs * 2` backwards.
  `fisher_batch_size` only groups the sampling draws, and is sized once for all models against `memory_limit_mb`.
- `fisher_mask_export(output, q)` returns per-variable boolean top-`K_q` masks for masked-training experiments;
  the consuming loop is `src/train/` work.

### Information flow (`results.information_flow`, per layer)

Activations are captured by temporarily assigning a recording wrapper to `layer.call` on each
selected layer *instance*, running one eager `model(x_sample, training=False)` pass, and restoring
every wrapper in a `finally` block, so the model is left exactly as it was handed in
(`analyzers/information_flow_analyzer.py`). Two properties of that mechanism are load-bearing: the
pass must be **eager** (under `model.predict(...)` Keras traces the forward function and the wrapper
is handed a `SymbolicTensor`, so nothing concrete is captured), and no functional feature-extractor
sub-model is sliced (that needs `model.input` / `layer.output`, which a subclassed model does not
have).

Per layer: `layer_type`, `output_shape`, `mean_activation`, `std_activation`, `sparsity`,
`positive_ratio`, `effective_rank`, `capture_index`.

Captured layer types: `Conv1D/2D/3D`, `Dense`, `Embedding`, `MultiHeadAttention`, `LSTM`, `GRU`,
`BatchNormalization`, `LayerNormalization`, `GroupNormalization`, `ReLU`, `PReLU`, `ELU`,
`LeakyReLU`, `Activation` and the 1-D/2-D/3-D global average/max pools. A layer that returns a
tuple, list or dict records its FIRST output (before, the tuple was stacked into one array whose
leading axis was the number of outputs, not the batch).

- `results.information_flow[model][layer]` is keyed in **forward-pass invocation order**, recorded
  at capture time; `capture_index` carries that position so the order survives a dict rebuild. The
  static layer walk is *not* depth order — sort on `capture_index`, never on iteration order.
- The capture batch is `min(config.n_samples, 200)` samples, further capped so the retained
  activations fit `config.memory_limit_mb` (default 2048; `None` is unbounded). A capped run logs a
  warning naming the old and new batch size.
- **All models in one run share ONE capture batch size — the minimum over them** — and it is
  reported as `results.information_flow_batch_size` (also written into the saved JSON).
  `effective_rank` is the singular-value entropy of a `(batch, features)` matrix and is therefore
  bounded above by `batch`, so a per-model batch would make the bigger model measure less
  information for a purely mechanical reason. MEASURED on a 64-filter and a 256-filter conv model
  at `memory_limit_mb=20`: sized per model they read `effective_rank` **195.05** (batch 200) and
  **77.38** (batch 79); at the shared batch of 79 they read **77.35** and **77.38**. Two runs are
  only comparable when this number matches.
- A weight-shared layer keeps the tensor from its **last** invocation, and its `capture_index` is
  that last position.

Reference command: `pytest tests/test_analyzer/test_analyzer_docs.py -k information_flow` runs the
analysis end to end and asserts both the populated dict and the written PNG, so this section cannot
go stale silently.

### Training dynamics (`results.training_metrics`)

| Field | Definition |
|---|---|
| `epochs_to_convergence` | first epoch reaching 95% of peak validation performance (`CONVERGENCE_THRESHOLD = 0.95`) |
| `training_stability_score` | std of validation loss over the last 10 epochs (`TRAINING_STABILITY_WINDOW`) |
| `overfitting_index` | mean (val loss − train loss) over the final 33% of training (`OVERFITTING_ANALYSIS_FRACTION`) |
| `peak_performance` | best validation accuracy, the epoch it happened, and the validation loss at that epoch (`None` when there is no validation loss); needs only a validation accuracy |
| `final_gap` | val loss − train loss at the last epoch |

A metric that cannot be computed is **absent** from its dict, never `0`: a history with only
`val_*` keys has no `overfitting_index` or `final_gap` (the training lookup excludes validation
prefixes, so the validation curve is never compared with itself), and a run whose peak validation
accuracy is 0 has no `epochs_to_convergence`. Histories may hold lists or `numpy` arrays; outputs
are native Python `int`/`float`. The dashboard and the training table print `n/a` for an absent
metric.

### Spectral (`results.spectral_analysis`, a `pandas.DataFrame`, one row per layer)

Always-reliable columns (no fitting, no distributional assumption — read these first):

| Column | Meaning |
|---|---|
| `stable_rank` | `sum(λ) / max(λ)`; divide by `min(M, N)` for capacity utilisation |
| `entropy` | normalised Shannon entropy of the eigenvalue distribution, `[0, 1]`; near 0 = rank collapse |
| `gini_coefficient` | eigenvalue inequality; > 0.8 = extreme concentration |

Fit-dependent columns (verify before trusting — see below):

| Column | Meaning |
|---|---|
| `alpha` | power-law exponent of the ESD tail; the primary training-quality indicator |
| `alpha_weighted` | `alpha * log10(λ_max)` on un-normalized eigenvalues — the **canonical** WeightWatcher name for this quantity (`METRICS.ALPHA_WEIGHTED`, "also called AlphaHat"); lower is better |
| `alpha_hat` | the SETOL papers' notation `α̂` for the same quantity. It is an **alias of `alpha_weighted`, not the other way round**, and it is not a WeightWatcher column name; the two columns are bit-identical (`(df['alpha_weighted'] == df['alpha_hat']).all()` is `True`, guarded by `test_analyzer_docs.py -k AlphaWeighted`) |
| `alpha_hat_normalized` | `alpha * log10(λ_max / N)`; a SETOL extra, not part of the WW metric set; comparable across differing layer widths |
| `learning_phase` | categorical from alpha (see the phase table) |
| `dominance_ratio` | `λ_max / sum(rest)`; > 1.0 = rank-1 spike |
| `xmin`, `D`, `sigma`, `num_pl_spikes` | fit threshold, KS distance, alpha standard error, tail size |
| `pl_pvalue` | bootstrap goodness-of-fit (Clauset et al. 2009); `-1.0` means the test did not run — read the caveats below before treating a low value as a rejection |
| `mp_softrank` | `λ_plus / λ_max`, where `λ_plus = σ²(1 + 1/√Q)²` is the **theoretical** Marchenko-Pastur edge computed by `calc_mp_edges` from the layer's own bulk variance. Values near 1 mean the whole spectrum sits inside its MP bulk (i.e. it looks random); small values mean the spectrum has grown well past the bulk. It is **not clamped**: a value above 1.0 means the entire spectrum lies inside its own theoretical edge. Measured on a two-model probe: `1.141264` and `0.708324` |

Contextual / expensive columns: `participation_ratio`, `min_participation_ratio`,
`concentration_score`, `erg_log_det`, `erg_delta_lambda_min`, `erg_satisfied`,
`rank_loss`, `weak_rank_loss`, `lambda_max`, `sv_max`, `sv_min`, `norm`, `spectral_norm`,
`log_norm`, `log_spectral_norm`, `log_alpha_norm`, `matrix_rank`, `num_evals`, `status`,
`warning`, `has_esd`, `alpha_unreliable`, `spectrum_truncated`. Identity columns: `model_name`,
`layer_id`, `name`, `layer_type`, `num_params`, `N`, `M`, `Q`, `rf`.

- `alpha_unreliable` is `True` when the fitted `alpha` exceeds `SPECTRAL_ALPHA_SANITY_MAX = 8.0`
  (WeightWatcher's unreliable-fit bound). The value is **flagged, never clamped** — a runaway alpha
  stays visible instead of being rewritten into a plausible "under-trained" label.
- `spectrum_truncated` is `True` when the SVD returned fewer singular values than `min(N, M)`. On
  that path **every column that counts or integrates over the WHOLE spectrum is `NaN`, not `0`** — a
  complete healthy spectrum also produces zeros, so zeros could not be told apart from truncation.
  That is `sv_min`, `rank_loss`, `weak_rank_loss`, `entropy`, `matrix_rank`, `norm`, `log_norm`,
  `stable_rank`, `log_alpha_norm`, `mp_softrank`, and the distribution-derived concentration ratios
  (`gini_coefficient`, `dominance_ratio`, `participation_ratio`, `min_participation_ratio`).
  Deliberately **not** NaN-ed, because they are computed from what a truncated SVD still returns:
  `spectral_norm`, `log_spectral_norm`, `lambda_max`, `sv_max`, `alpha_weighted` / `alpha_hat` /
  `alpha_hat_normalized` (all from that λ_max), plus `concentration_score` and
  `critical_weight_count`, which come from the weight matrix itself — that matrix was read in full.
  `stable_rank` mattered most: it is in `SPECTRAL_DEFAULT_SUMMARY_METRICS`, so it was being
  averaged into `spectral_summary` and drawn on the dashboard as a real capacity figure while
  systematically under-reporting (the mass it integrates over is exactly what is missing).
- `gini_coefficient`, `dominance_ratio`, `participation_ratio`, `min_participation_ratio`,
  `concentration_score` and `critical_weight_count` require `spectral_concentration_analysis=True`
  (the default), and are absent from the frame when it is off.
- `spectral_randomize=True` adds `has_trap`, `trap_tested`, `num_rand_spikes`, `trap_severity`,
  `trap_severity_label`, `trap_threshold`, `mp_lambda_minus`, `mp_lambda_plus`, `rand_sv_max`,
  `rand_sv_ratio` and `rand_distance`. **`has_trap` is `any()` over the
  `spectral_n_randomizations` permutations**, and every other trap column — including
  `num_rand_spikes`, which is an `int` again — plus the spectrum the overlay plots its spike
  markers from come from **ONE representative draw: the worst-severity one**. Only the
  randomization-only diagnostics (`rand_sv_max`, `rand_distance`, `rand_sv_ratio`) are means.
  This was a blend before, which meant four published quantities could describe four different
  permutations and contradict each other. The severity **label** is floored at `mild` whenever
  `has_trap` is `True` (the severity **number** is never altered), because a genuine detection
  just over the 0.1 threshold would otherwise publish `has_trap=True` beside `label='none'`.
- **`trap_tested` says whether a verdict was ever REACHED; read it before `has_trap`.** It is
  `False` for a layer whose spectrum is pooled from several matrices — an `LSTM`/`GRU` kernel
  *plus* its recurrent kernel — because `detect_correlation_trap` builds its Marchenko-Pastur
  edges from a single `(N, M)` aspect ratio, and a pooled spectrum of matrices with different
  aspect ratios has no single bulk. Such a layer carries `has_trap=False`, which means *no trap
  was found*, **not** *tested and clean*: `trap_severity` is `NaN`, `mp_lambda_plus` /
  `mp_lambda_minus` / `trap_threshold` are `NaN`, and the overlay titles it
  *"trap test not applicable (pooled spectrum: no single MP bulk)"* in neutral grey rather than
  the green "Clean". The raw randomization diagnostics (`rand_sv_max`, `rand_distance`,
  `rand_sv_ratio`, the randomized ESD) are still published for those layers — they describe no
  threshold, so pooling does not invalidate them. `mp_softrank` is likewise `NaN` for the same
  reason. `has_trap` is kept a pure `bool` rather than `NaN` on purpose: a `NaN` would widen the
  column to `float64` and make every later `bool` assignment warn.
- **The trap threshold changed on 2026-09-02, and `schema_version` went 2 -> 3 with it.**
  `trap_threshold` is now `λ₊ + c_TW·λ₊·M^(-2/3)·f(Q)` with `f(Q) = Q^(-1/6)·(1+√Q)^(-2/3)`,
  Johnstone's (2001) Tracy-Widom scale, and `SPECTRAL_TW_SAFETY_FACTOR` is `3.0` rather than `1.0`.
  The previous offset was not proportional to `λ₊`, so the verdict depended on the absolute scale of
  the weights: on identical clean spectra the false-positive rate ran from `0.000` at `s = 1e-2` to
  `0.107-0.128` at `s = 1e2` and above. It is now flat at `0.005-0.010` across four decades of
  scale, with detection power `1.000` against a planted element trap at amplitude ≥ 20. Values from
  an older `analysis_results.json` are NOT comparable. `CORRELATION_TRAPS.md` §0 has the derivation
  and the divergence from WeightWatcher.

Alpha phases:

| `alpha` | Phase | Reading |
|---|---|---|
| `< 0` | `failed` | fit did not converge — use `stable_rank` / `entropy` instead |
| `[0, 2.0)` | `over-trained` | very heavy-tailed (α<2 has infinite ESD variance); correlation traps / rank-1 spikes; lower the LR, raise the batch size |
| `[2.0, 6.0]` | `good` | heavy-tailed, the normal SOTA working range. **This band contains SETOL's α≈2 critical point** — it is not subdivided here |
| `> 6.0` | `under-trained` | nearly random; check the layer is receiving gradients |

> **This table previously listed six labels — `failed`, `over-regularized`, `ideal`,
> `good`, `fair`, `under-trained` — and three of them could never appear.**
> `classify_learning_phase` returns exactly four: `failed`, `over-trained`, `good`,
> `under-trained`. The narrow `ideal` band `[2.0, 2.5)` and the `fair` band were SETOL-
> paper sub-ranges that decision **D-009 explicitly forbids** reinstating, because
> WeightWatcher's labels are authoritative here (α<2 is literally "over-trained" in WW).
> A user filtering `df['learning_phase'] == 'ideal'` — which this table told them to do —
> got an empty result. The funnel diagram colours by these labels too, so it could never
> produce the three phantom categories. **Do not re-add a sub-range label without
> reversing D-009 in `decisions.md` first.**

Two things the phase table does *not* tell you, both of which the analyzer reports
separately:

- `alpha_unreliable` is `True` above `SPECTRAL_ALPHA_SANITY_MAX = 8.0`. The value is
  **flagged, never clamped** — a runaway alpha stays visible rather than being rewritten
  into a plausible "under-trained" label.
- A `failed` fit (`alpha < 0`) is a **sentinel**, and it is excluded from the summary
  means by `status`, not by value. `spectral_summary['failed_layers']` reports how many.

The full theory, including the ERG condition and the funnel diagnostic, is in `SETOL.md`;
correlation traps are in `CORRELATION_TRAPS.md`.

### Truncated spectra

When a layer has more than `spectral_max_evals` eigenvalues, the analyzer computes only the
LARGEST of them, with a `svds` decomposition whose `k` is bounded by the cap. The row is
still produced and `spectrum_truncated` is `True` — but the small singular values were
never computed, so any quantity that **integrates over the whole spectrum** is reported as
`NaN` rather than as a number that silently omits a tail:

| Column | Why a truncated spectrum cannot answer it |
| --- | --- |
| `norm`, `log_norm` | Σ λ — the missing tail is mass the sum never saw |
| `stable_rank` | `(Σ λ) / λ_max` — a strict *under*-estimate, because the mass it integrates over is exactly what is absent. This is the damaging one: it is in `SPECTRAL_DEFAULT_SUMMARY_METRICS`, so before the policy existed it was averaged into `spectral_summary` and drawn on the dashboard as a real capacity-utilisation number |
| `log_alpha_norm` | `log10 Σ λ^α` — integrates the entire spectrum |
| `entropy`, `matrix_rank`, `weak_rank_loss`, `rank_loss` | defined over all λ |
| `mp_softrank` | its λ⁺ is built from the whole-spectrum mean, so "the theoretical MP edge" was not this layer's edge |
| `gini_coefficient`, `dominance_ratio`, `participation_ratio`, `min_participation_ratio` | Lorenz-curve and ratio quantities that divide by the total |

What **survives** truncation, because a truncated SVD still returns it or it came from the
weight matrix, which was read in full: `spectral_norm`, `log_spectral_norm`, `lambda_max`,
`sv_max`, `alpha_weighted`, `alpha_hat`, `alpha_hat_normalized`, `concentration_score` and
`critical_weight_count`.

`_get_summary` filters with `notna()`, so a NaN never poisons a model-level mean. A model
whose layers are *all* truncated simply has no `stable_rank` in `spectral_summary` at all —
the key is absent rather than present-and-NaN.

This policy was inert until `F-079`: `spectral_max_evals` appeared both as an admission
gate and as the trigger for truncation, and with `n_comp` pinned to `M` the two conditions
could never both hold. `spectrum_truncated` was `False` on every row the analyzer had
produced. The gate now applies `spectral_min_evals` only, and `max_evals` actually bounds
`k` — it previously only selected the branch, so a 20000-wide layer under a 15000 cap ran
`svds(k=19999)`, a near-full ARPACK decomposition *more* expensive than the dense SVD it
replaces. Pinned by `tests/test_analyzer/test_spectral_truncation_policy.py`.

## Gotchas

- **`model_performance[m]['accuracy']` is `None` when the model has no accuracy metric, never
  `0.0`.** Keras 3 reports the aggregated compiled metrics under the single name
  `compile_metrics`, so the accuracy is resolved from `get_metrics_result()` and by metric CLASS
  (`SparseCategoricalAccuracy` and friends), which also finds a metric you renamed. Before this,
  every normally-compiled model reported `accuracy: 0.0` at `status: 'success'` — a value a real
  classifier can produce, so it was indistinguishable from a real score. A failed evaluation
  reports `None` too; read `status` before reading the number. `results.model_metrics[m]` keeps
  the raw `compile_metrics` key as well.
- **`schema_version` went 4 -> 5 with the Fisher analysis.** Existing keys keep their meaning; the artifact gains
  `fisher_summary`, `fisher_summary_per_model`, `fisher_gradient_recall`, `fisher_token_level` and
  `fisher_persistence`, and (only under `json_include_fisher_raw`) the per-parameter `fisher_analysis` table.
  `analyzer_version` is `1.3.0`.
- **`loss` is `None` for a model that failed to evaluate, and `schema_version` went 3 -> 4 with
  it.** Until 2026-09-02 both failure branches wrote `0.0`, so the same record reported the
  accuracy honestly as `None` and the loss as a PERFECT `0.0` — the third instance in this package
  of a failure sentinel that is a legal success value. A stored `analysis_results.json` written
  before the bump reports an unevaluated model's loss as a flawless score, so the two cannot be
  compared without reading the stamp. The `summary_dashboard.png` performance table now prints
  `n/a` rather than `0.000` for an unavailable metric; a genuine `0.0` still prints as `0.000`.
  The evaluation warning also carries its traceback (`exc_info=True`) — for a failure such as
  `dtype='string' is not a valid dtype for Keras type promotion` the traceback is the only thing
  that names the offending loss or metric. That message comes from a bare Python `str` reaching a
  promoting `keras.ops` op inside the MODEL's own compiled loss or metric, never from string
  labels in `y`: Keras standardizes the data dtypes and casts in `Loss.__call__` before any metric
  op runs, so every data-borne route raises something else. The diagnostic signature is that
  `predict` succeeds on the same model while `evaluate` fails.
- **An analyzer-side bug in the evaluation post-processing now RAISES.** The `try` around
  `model.evaluate` no longer covers the post-processing, so a `KeyError`/`AttributeError` in the
  analyzer's own code surfaces instead of being logged as a per-model `status: 'error'`. One MODEL
  failing to evaluate still only skips that model — that invariant is unchanged and guarded.
- **`weight_stats[m][w]` carries a `status` and a `degenerate_fields` list; read them before
  reading the numbers.** A freshly-initialised model is legal input, and its zeros-initialised
  tables make several statistics undefined or unrepresentable. Five mechanisms were measured:
  zero-variance moments (`scipy.stats.skew` / `kurtosis` return `NaN` on a constant, all-zero,
  length-1 or length-2-equal vector); `float32` reduction OVERFLOW (`np.full((1000,1000), 1e20,
  'float32')` gives `l2 = inf` although every element is representable); `float32` UNDERFLOW of the
  second moment on a **non-constant** tensor (`randn * 1e-30` gives `skewness = NaN`, which is why
  the classifier keys on `np.isfinite` of the RESULT and never on "is the tensor constant"); an
  already-corrupt tensor; and raises from the statistics themselves (a zero-size tensor, a
  `float16` tensor — neither is a `LinAlgError`). The three statuses:

  | `status` | meaning |
  |---|---|
  | `success` | every statistic is finite as computed |
  | `degenerate` | the tensor is finite and legal, but a statistic was recomputed at `float64` (overflow/underflow/`float16`) or SUBSTITUTED with `0.0` (`skewness`, `kurtosis`, `spectral` — undefined for a zero-variance distribution). `degenerate_fields` names every affected leaf |
  | `non-finite` | the WEIGHTS themselves contain `NaN`/`inf`. Statistics are published as computed, never repaired, so a corrupt model stays distinguishable from a merely degenerate one |

  An empty weight tensor is skipped entirely (with a warning) rather than given statistics.
  Until 2026-09-02 the `NaN` from the first mechanism reached the concatenated PCA feature matrix
  and sklearn's missing-value `ValueError` propagated out of `analyze()`, losing every other
  analysis and writing nothing to disk — a stock `BeitAttention(use_relative_position_bias=True)`,
  `KMeansLayer` or `VectorQuantizer(use_ema=True)` triggered it under the default config.
- **`training_history` takes the `.history` dict, not the Keras `History` object.** Its keys must
  match the `models` keys exactly, or training dynamics silently produces nothing.
- **`pl_pvalue` semantics, and two known divergences from Clauset et al. 2009.**
  `-1.0` (`SPECTRAL_PVALUE_NOT_COMPUTED`) means the test **did not run** and is not a rejection:
  it is returned when the tail above `xmin` has fewer than 5 points, when the observed KS distance
  is unavailable, and when no bootstrap draw produced a successful fit. Before the sentinel was
  wired through, a tail shorter than the fitter's 10-point floor was reported as exactly `0.0` —
  indistinguishable from "certainly not a power law" — on a measured 30% of layers. Two
  asymmetries remain, both of which push the p-value **downward**, i.e. towards falsely rejecting
  the power law:
  1. the observed KS distance is the one from the reported fit (fixed `xmin`), while each synthetic
     bootstrap sample is refitted with a **free** `xmin` search, which minimises `D_syn`;
  2. bootstrap draws whose own fit fails are dropped from the numerator while the denominator stays
     `n_bootstraps`.
  One exit still returns a decisive `0.0` rather than the sentinel: `alpha <= 1.0` or `xmin <= 0`,
  which is a genuinely unusable fit rather than an uncomputable test.
- **Two deliberate divergences from WeightWatcher, in metrics this README frames as
  "WeightWatcher/SETOL".** Neither is a bug and neither will be "restored to parity".
  1. **`rank_loss` / `matrix_rank` take their tolerance from the weights' SOURCE dtype**, not from
     the float64 the SVD runs in. WeightWatcher casts `W.astype(float)` before the SVD
     (`weightwatcher.py:2822`, `:2861`) and so reads `np.finfo(float64).eps = 2.22e-16`; that cast
     is an artifact of scipy compatibility, not a decision about precision. MEASURED on an 80x60
     **float32** matrix of exact rank 40: WW's tolerance reports `rank_loss = 0` while the 20
     surplus singular values sit at 1.3e-6..6.9e-6, i.e. float32 round-off of an exact zero, three
     orders of magnitude above the float64 tolerance. For a float64 source the two agree
     bit-for-bit.
  2. **The Glorot normalization (`spectral_glorot_fix`) is restated in this package's flattened
     conv dimensions**, because a conv kernel is matricized to ONE `(kh*kw*in_c, out_c)` matrix
     here while WeightWatcher decomposes it per receptive-field position. `kappa` is
     `sqrt(2/(fan_in+fan_out))` with Keras' own fans (`fan_in = kh*kw*in_c`,
     `fan_out = kh*kw*out_c`); WW's `(N+M)*rf` is correct only for ITS per-slice `N`/`M`. Copying
     WW's spelling here double-counts `kh*kw` — measured 0.0177667 against the true 0.0340207 on a
     `(3,3,64,128)` kernel.
- **Do not trust `alpha` when** `pl_pvalue < 0.1` (the ESD probably is not a power law),
  `sigma > alpha / 3` (the CI spans several phases), `num_pl_spikes < 50` (MLE variance too
  high), or the layer exceeded `spectral_max_evals` (a truncated SVD fits `alpha` to a
  truncated tail and biases it upward — see [truncated spectra](#truncated-spectra)).
- `lambda_max` and every norm-based column (`norm`, `spectral_norm`, `log_norm`,
  `log_spectral_norm`, `log_alpha_norm`) are **not comparable across architectures**; `alpha` is
  roughly scale-invariant. `alpha_weighted` / `alpha_hat` are the exception WeightWatcher makes:
  it reports α̂ as "suitable for DNNs of differing hyperparameters and depths simultaneously" —
  but that claim is for the **layer-averaged** α̂, `(1/L) Σ_l α_l log10 λ_l^max`, while this
  DataFrame carries the **per-layer** term. Average the column over a model's layers before
  comparing two architectures; a single row is a within-model ranking quantity.
- Conv2D kernels are matricized `(kh, kw, in_c, out_c) -> (kh*kw*in_c, out_c)`, which destroys
  spatial structure. Spectral metrics describe the linear map, not the convolution.
- Which layers are read: `Dense`, `Embedding`, `Conv1D/2D/3D`, their `*Transpose` forms (the two
  channel axes of the transposed kernel are swapped first, so the columns are always the output
  channels), `LSTM` and `GRU` (the kernel AND the recurrent kernel; their eigenvalues are pooled).
  `DepthwiseConv2D` and `SeparableConv2D` have no single-matrix reading and are skipped (layer type
  `unknown`). A `Wrapper`/`Bidirectional` layer and the cell of an RNN layer are not listed as layers
  of their own (`utils.recursively_get_layers`), so no tensor is analyzed twice.
- `concentration_score` has no absolute scale — use it only to rank layers within one model.
- Layers with fewer than `spectral_min_evals` eigenvalues never appear in the DataFrame at all.
- `random_state` does **not** reach `_power_iteration`. That function is reachable only via
  `get_top_eigenvectors(method='power_iteration', rng=...)`, and the analyzer's single call
  site uses the default `method='direct'` and passes no `rng` — `direct` pins ARPACK's own
  `v0` to a constant for reproducibility instead (see `spectral_metrics.py` D-003). No
  configuration value can make a power-iteration result reproducible, so the field's
  documentation no longer claims to.
- Multi-input models are detected and warned about; calibration and information flow are
  limited for them.
- Spectral analysis is the expensive part: an SVD per layer, x`spectral_bootstraps` if
  `pl_pvalue` is on, and x`spectral_n_randomizations` (default 5, not 2) if `spectral_randomize`
  is on. The alpha fit itself is quadratic in the eigenvalue count, so cost grows with layer width
  faster than layer count — see the `spectral_bootstraps` row for the measured ~119 s/layer worst
  case at defaults. Turn `analyze_spectral` off for quick runs.
- `AnalysisResults` holds numpy arrays and a DataFrame; JSON serialization drops them unless the
  `json_include_*` flags are set.

## See also

- `AGENTS.md` — module map and authoring rules.
- `SETOL.md`, `CORRELATION_TRAPS.md` — the theory behind the spectral metrics.
- `SPECTRAL_CHEATSHEET.md` — text-only theory companion: why the metrics are what they
  are, universality classes, the R-transform origins of α/α̂, the ERG condition, the
  funnel, traps, and one-paragraph verbal explanations of each headline metric.
- Tests: `tests/test_analyzer/`.
