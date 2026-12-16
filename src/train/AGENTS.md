# Training Scripts

Training pipelines for models in `dl_techniques/models/`. One directory per runnable pipeline. The 18 directories that plan 0cf2bb0d
emptied sit in the package `models/` (python path `train.models.<name>`, flat by leaf name); every other trainer directory is
still at the top level of `src/train/` until a later plan moves it, and the two family containers `time_series/` and
`language/` keep their trainers one level further down. The key=value
front door, `python -m train` and `from train.api import ...`, lives in `api/`: see "Front door" below.
`REPO_MAP.md` maps the model/trainer/test triangle, including the trainers whose directory name
differs from the model package they train.

`research/benchmarks/` (repo root) holds dated external SOTA snapshots (embeddings, LLM, vision,
VLM) plus a metric-definition reference. Consult them **before** starting a run at the relevant
scale, so the target is realistic rather than ten points below open weights.

> **Read [`GUIDE.md`](GUIDE.md) before changing a trainer.** It records the defect patterns found
> in these entry points (failed runs that exit 0, writes that cost the weights, GPU selection,
> CSV logs, seeding), each with the guard that now prevents it. Model-side patterns are in
> `src/dl_techniques/models/GUIDE.md`.

## File naming

Name scripts `train_<model>.py`, **not** `train.py`. A file named `train.py` shadows the `train`
package and breaks `from train.common import ...`.

## Training script patterns

Six shapes. Pick the closest exemplar and copy it; do not re-derive the scaffold.

| Pattern | Used by | Exemplar to copy | Monitor |
|---|---|---|---|
| **Pattern 1: Vision classification** — `train.common.classification_data` (`load_classification_data` / `load_split_arrays`) + `create_base_argument_parser()` + the full evaluation pipeline | ConvNeXt, CapsNet, CoshNet, CliffordNet, ResNet (ImageNet only), AlexNet, PowerMLP (the loader and the evaluation pipeline, but its own parser, not `create_base_argument_parser()`; see `src/train/power_mlp/README.md`), ViT, SOM, MobileNet, RBF-ProtoNet, MothNet, VAE; KAN is synthetic tabular; DeepSORT embedding (`deepsort/`: PK identity batches over synthetic/Market1501 data, cosine-softmax or triplet loss, CMC/mAP retrieval eval; own parser since the loader has no ReID source) | `src/train/alexnet/train_alexnet.py` (the ViT, ResNet, ConvNeXt and CliffordNet scripts it once followed were replaced by run configs of `python -m train image_classification`, plan 0cf2bb0d) | `val_accuracy` |
| **Pattern 2: Time-series / probabilistic** — synthetic generators, local argparse (the base parser's `--dataset` choices do not apply), `include_terminate_on_nan=True`, analyzer behind a `--deep-analysis` flag | AdaptiveEMA, DeepAR (N-BEATS, PRISM, xLSTM, ETS, TiRex, TimeStral and MDN moved to `python -m train time_series_forecasting`, plan 0cf2bb0d) | `src/train/time_series/deepar/` | `val_loss` |
| **Pattern 3: NLP pretrain/finetune** — `train.common.nlp` for tokenization, text datasets, warmup LR, callbacks; model code stays local | BERT, FNet, tree_transformer, GPT-2, wave_field | `src/train/bert/pretrain.py`, `src/train/bert/finetune.py` | `val_loss` |
| **Pattern 4: Denoising / detection / dense prediction** — file-based (or in-memory dense-label) datasets, domain callbacks appended to a `create_callbacks()` wrapper | BFCNN, BFUNet, ConvUNeXt denoiser (`bfunet/`), ConvUNext segmentation (`convunext/`), YOLO12-COCO, ResNet, DarkIR, LightGlue (`lightglue/`: frozen SuperPoint front end, loss through `add_loss`, README lists the run directory and the flags), SiamFC (`siamfc/`: centered COCO/synthetic pairs, radius-label logistic loss), DaSiamRPN (`dasiamrpn/`: per-anchor cls/reg losses over the reference anchor grid) | `src/train/bfunet/train_bfcnn_denoiser.py` | `val_loss` / `val_psnr` |
| **Pattern 5: Depth estimation** — `train.common.megadepth` pipeline, depth metrics + visualization callbacks from `dl_techniques` | Depth Anything (run config `src/train/configs/depth_estimation/depth_anything_megadepth.yaml` of `python -m train depth_estimation`; the script was deleted, plan 0cf2bb0d) | `src/train/common/depth_run.py` | `val_loss` |
| **Pattern 6: Byte-level LM pretrain** — no tokenizer at all: `dl_techniques.datasets.byte_lm` packs raw UTF-8 into causal windows, and the auxiliary loss arrives through the model's `add_loss` rather than a custom `train_step` | H-Net | `src/train/hnet/common.py` | `val_loss` |
| **Pattern 7: Sequence-generative with a paper's own metrics** — a GENERATOR over unlabelled sequences, so the validation signal is the objective and the run's real output is a set of paper columns rather than a single monitor. `dl_techniques.datasets` owns the data semantics, the model owns a dict output, a `keras.losses.Loss` composes the ELBO, and the trainer evaluates with domain metrics that no stock callback provides | Topographic VAE (`topographic_vae/`): transformation sequences from `datasets/vision/transform_sequences.py`, `TopographicVAELoss`, and an evaluation block carrying `log p(x)` (IWAE) + `equivariance_error` + `capcorr` — the last two kept together because the first cannot distinguish equivariance from invariance | `src/train/topographic_vae/train_topographic_vae.py` | `val_loss` |

| **Pattern 8: NLP pretrain whose auxiliary term rides `add_loss`, with a post-hoc analysis block** — Pattern 3's data path unchanged, with four deviations that are each load-bearing. (i) The model adds its auxiliary term through `add_loss`, so the head MUST be constructed with `aggregate_backbone_losses=True`; without it the term is computed every step, discarded, and the run produces a non-topographic model with a healthy curve. (ii) Pretraining is ~one pass over a stream and Keras only validates at epoch ends, so the validation cadence IS the virtual epoch length — `fit(steps_per_epoch=eval_every_steps)` — which makes the step count `eval_every_steps * epochs` rather than one pass, so `--train-steps` pins it and both numbers are logged before the first step. (iii) The run assembles its OWN callback list rather than calling `create_nlp_callbacks`, because that helper unconditionally installs `keras.callbacks.EarlyStopping` and this pattern's stopping rule is a different question. (iv) The run's real output is a paper figure set from `dl_techniques.metrics`, not a single monitor, and the reported loss must be SPLIT so a rising curve can be attributed | TopoLM (`topolm/`): `SpatialSmoothness` taps on both branch outputs, `ConsecutiveIncreaseEarlyStopping` for the paper's three-consecutive-increases rule, `SpatialLossLogger` for the task/spatial split, and an evaluation block running t-map -> joint BH-FDR -> cluster growing -> Moran's I | `src/train/topolm/common.py` + `src/train/topolm/pretrain.py` | `val_loss` |

**The VAE trainer (`src/train/vae/`) is Pattern 1 with a generative output instead of a monitor.**
It reads the shared arrays by `--dataset` (MNIST, CIFAR, or the six EMNIST splits through
`load_emnist_split_arrays`, below) and its real product is a figure set in
`<run>/visualizations/`: reconstructions with the worst rows, one card per class, prior samples
against the encoder's own posterior, a t-SNE latent atlas, decoded class morphs (and an animated
GIF), the per-dimension KL, and the decoded manifold of a 2-D latent. `figures.json` records what was
written, what failed and every number quoted; a figure that raises is collected there and never fails
the run. Its README carries the flags, the measured recipe probe and the measured runs. Two shared
pieces exist because of it: `classification_viz.TOTAL_LOSS_ALIASES` (the dashboard reads a
`train_step`-owning model's total as `total_loss` as well as `loss`) and
`classification_viz.COMPONENT_LOSS_KEYS` (the `Loss components` panel, drawn only when a history
holds a component, so every other trainer's dashboard PNG is unchanged).

**`src/train/mothnet/` fits none of the eight patterns either**, and is the reference for
*hand-assembling figures from `dl_techniques` plugins*. Its training loop is its own
(`train_hebbian`), and it is the only trainer that registers library classification
templates against a `ClassificationResults` it builds itself. Copy it for a bespoke loop
that wants the library's figure families: `_visualize_or_warn` is the house answer to
`visualize()` swallowing errors and returning `None`, and the trainer derives
`class_names` from the classes **actually present** rather than a hardcoded range —
required, because `ConfusionMatrixVisualization` calls sklearn's `confusion_matrix`
without a `labels=` argument (decision D-007). Its `final_{classification_report,
per_class_analysis,error_analysis}.png` trio renders on the LAST epoch only, reusing the
object already in hand rather than re-predicting; `roc_pr_curves` is deliberately absent
because MothNet carries no `y_prob`. It defines its own `run_model_analysis` — a local
four-argument function, NOT `train.common`'s five-argument one, which also takes
`test_data`.

**`src/train/hkan/` fits none of the six patterns.** HKAN is a tabular regression model whose default
training is a closed-form, layer-by-layer least-squares fit (`HKAN.fit_closed_form`), with stock `fit()`
as an option (`--training-mode closed_form | backprop | closed_form_then_backprop`). Copy it for a model
trained without an epoch loop: a purpose-built parser, `refuse_existing_run` + `attach_run_log` +
`write_summary_json`, repeats with derived seeds, median and IQR in `results_summary.json`. Its README
lists the flags, the per-mode run directory and the measured runs.

**Every replaced trainer directory keeps a README.** The 18 directories of `src/train/models/` (`vit/`, `resnet/`, `beit/`, `energy_transformer/`, `dino/`, `convunext/`, `accunet/`, `cliffordnet/`, `depth_anything/`, `convnext/`, `yolo12/`, `nbeats/`, `prism/`, `xlstm/`, `ets/`, `tirex/`, `timestral/`, `mdn/`) hold a README each and no trainer
(`convnext/` and `yolo12/` also hold one retained trainer each, `train_convnext_v2_mae.py` and `train_multitask.py`): the config command, what the config sets, the old-flag to new-key table, what is refused, and the files a run writes. Each is a DOCUMENT of
`tests/test_train/test_api/test_the_readme_commands_run_to_the_claim.py`, so its commands are run up to the claim; a new replaced directory adds its README there.

**ConvUNext segmentation is trained through the front door, not by a script of its own.** Its two scripts and its
orchestrator were replaced in plan 0cf2bb0d by the run config
`src/train/configs/image_segmentation/convunext_oxford_pet.yaml`, run as
`python -m train image_segmentation config=src/train/configs/image_segmentation/convunext_oxford_pet.yaml`; its
directory, `src/train/models/convunext/`, keeps its README (the key table that replaces the old flags, what is refused and the measured history). Its
denoiser counterpart stays in `src/train/bfunet/` (`train_convunext_denoiser.py`). Notes that hold for the denoiser: it
writes the Keras layer table to `model_summary.txt`, records `test_eval.final_reused_best` when its last epoch is the
best, writes one `Visualizations: N written (...)` line to `run.log` with `visualizations.{files, failed, seconds}`
(`failed` is a list of figure names), and redraws its dashboard on the shared cadence (every epoch up to 39 epochs).

`create_base_argument_parser()` supplies `--dataset`, `--image-size`, `--epochs`, `--batch-size`,
`--learning-rate`, `--weight-decay`, `--lr-schedule`, `--patience`, `--gpu` and `--show-plots`; add
model-specific arguments on top of it.

> **Never double weight decay.** `AdamW` applies decoupled weight decay internally, so do not also
> pass `kernel_regularizer=L2(weight_decay)` — the penalty inflates the loss and the optimizer
> decays the parameter again. Use `AdamW(weight_decay=...)` alone (preferred, matches most paper
> recipes) or `Adam` + `kernel_regularizer=L2(...)`, never both.
>
> **`L2(wd)` is twice the SGD weight decay `wd`.** Keras `L2(l)` adds `l * sum(w^2)` to the loss, whose gradient is
> `2 * l * w`; the SGD weight decay of He et al. 2015 and of `torch.optim.SGD(weight_decay=wd)` adds `wd * w`. To give an SGD
> model the paper's decay, pass `kernel_regularizer=train.common.optimizer.sgd_weight_decay_regularizer(wd)`, which is `L2(wd / 2)`:
> `train_resnet.py` and `train_vit.py` (both deleted, plan 0cf2bb0d), `train_rbf_protonet.py` and `api/recipes.py:_weight_decay_regularizer` do (D-042 and D-048 of plan
> 98b866fb; D-042 measured a real SGD step shrinking a weight 2.0000 times as far under `L2(wd)`; `vit` and `rbf_protonet` passed
> `L2(weight_decay)` under `--optimizer sgd` until D-048). Do not build an `L2` from a decay inline:
> `tests/test_train/test_the_sgd_weight_decay_has_one_rule.py` fails any module under `src/train` or `src/applications` that does.
> The `image_segmentation` task builds no such penalty, so it refuses `optim_args.optimizer=sgd` with a positive `optim_args.weight_decay`
> (D-047).
>
> **A decay only AdamW would receive is refused, not dropped.** A trainer that hands `weight_decay` to the optimizer for AdamW only
> (`if adamw: opt_config["weight_decay"] = ...`) and builds no sgd penalty trained `--optimizer sgd --weight-decay 5e-4` with no decay
> and said nothing (`dasiamrpn`, `deepsort`, `mambalct`, `siamfc`, `yolo12/train_coco` (deleted, plan 0cf2bb0d), `models/yolo12/train_multitask`, `dit`, and
> `train.common.build_optimizer` for every trainer behind it; D-049, D-063 of plan 98b866fb). Such a function calls
> `train.common.optimizer.refuse_a_dropped_weight_decay(optimizer_type, weight_decay, trainer=...)`, which raises for a positive decay
> beside any other optimizer; `tests/test_train/test_the_sgd_weight_decay_has_one_rule.py` finds, by AST, any function with that shape
> that neither refuses nor builds the sgd penalty (`api/optim.py` is waived there, with its reason: it hands the decay to the model).

> **A failed run does not exit 0, and that includes a failure one call below `main`.** A broad
> `except` (bare, `Exception`, `BaseException`) anywhere under `src/train` re-raises, exits
> non-zero, or records the failure and fails the run after the rows and the report are written
> (D-095). Two kinds may log and go on: a handler around an optional artifact (a figure, a log
> line, a best-effort extra), which must log the exception and must not guard `fit`, `evaluate`,
> a model save or load, `export` or a `run_io` writer; and a named exemption with a reason (a
> fallback value, a cleanup, an optional import). Both are listed in
> `tests/test_train/test_a_broad_handler_outside_main_is_classified.py`; an unlisted handler
> fails that census. Handlers inside a `main` are censused by
> `tests/test_train/test_a_failed_trainer_run_does_not_exit_zero.py` (D-176, D-183, D-184 of
> plan-2026-10-14T062616-81938e81).

### `train.common.nlp` API

| Function | Purpose |
|----------|---------|
| `create_tokenizer(encoding, max_len, ...)` | `TiktokenPreprocessor` with `cl100k_base` defaults |
| `load_text_dataset(name, split, max_samples, as_supervised)` | TFDS text dataset loading |
| `preprocess_mlm_dataset(ds, preprocessor, seq_len, batch)` | Tokenize + batch for MLM (deliberately no `.cache()`) |
| `preprocess_clm_dataset(ds, preprocessor, seq_len, batch)` | Concat-and-chunk packed CLM; the signature has **no** `streaming` parameter |
| `preprocess_clm_packed_dataset(...)` | Lower-level packed CLM with `repeat=True` for explicit step-budget loops |
| `preprocess_classification_dataset(ds, preprocessor, seq_len, batch)` | Tokenize + batch with labels |
| `estimate_clm_steps_per_epoch(num_articles, max_seq_length, batch_size, override=None, avg_tokens_per_article=440)` | **The canonical chunk-aware steps-per-epoch helper. Never roll a local `_estimate_steps_per_epoch`.** |
| `create_warmup_lr_schedule(lr, epochs, steps, warmup_ratio)` | Warmup + cosine decay (defined in `dl_techniques.optimization.schedule`, re-exported here) |
| `create_nlp_callbacks(name, prefix, ...)` | `create_callbacks` with NLP defaults and TensorBoard on |
| `evaluate_mlm_model(mlm_model, preprocessor, test_texts=None)` | Qualitative MLM probe + `visualize_mlm_predictions` |
| `run_finetune_post_training_analysis(config, model_name, create_initial_model, results_dir)` | Full `ModelAnalyzer` comparison over Initial/Best/Final. `results_dir` is REQUIRED with no fallback on purpose |
| `build_headed_model_from_encoder(model_cls, encoder_path, task_config)` | The fine-tuning model for any task (an `NLPTaskConfig` or a dict of its fields); the bert, fnet, tree_transformer and `bert/wikipedia` sentiment scripts pass `sentiment_task_config(num_classes, dropout_rate=0.1)`. `model_cls.from_config` over the HEADLESS encoder checkpoint's own config with `include_top=True` (nothing about the architecture is restated), then `load_pretrained_weights`. A failed load **raises** — never a random-init fallback. The head is the model's own `task_head` (its default pooling, the finalized output); the saved artifact reloads as the model class (`BERT`/`FNet`/`TreeTransformer`), not a Functional graph |
| `set_backbone_trainable(model, trainable)` | The two-stage freeze: every layer but the one NAMED `task_head` is set by loop. **Never** `model.trainable = False` + `task_head.trainable = True` (leaves 0 trainable weights) and never `model.trainable = True` to unfreeze after a per-layer freeze (a no-op) |
| `sentiment_final_model_filename(model_name)` | `f"{model_name}_sentiment_final_best.keras"` — called at both the save site and the read site |
| `best_checkpoint_path(results_dir)` (in `common/callbacks.py`) | `<results_dir>/best_model.keras` — the ONE producer of the best-checkpoint path |

> **A path or filename known in two places is a function, not a string typed twice.** Those last
> two exist because a write site and a read site once disagreed, and every default fine-tuning run
> crashed at the end loading a file nothing wrote. Both ends of the contract call the producer.

> **Pattern 6 shares the corpus, not the tokenizer.** `train.common.nlp` builds a
> `tiktoken.Encoding` inside its generator thread, so a `vocab_size = 256` byte model cannot
> use `preprocess_clm_dataset` at all. `dl_techniques.datasets.byte_lm` is the byte-unit
> rebuild of exactly those transforms — including `estimate_byte_clm_steps_per_epoch`, the
> sibling of `estimate_clm_steps_per_epoch`. Both pipelines consume the SAME
> `load_wikipedia_train_val` text stream, so the conventions below apply unchanged.

**Wikipedia/HF conventions** (`dl_techniques.datasets.nlp.load_wikipedia_train_val`):
`min_article_length` defaults to `0` (packed CLM uses every token; pass 500+ only when a consumer
treats one document as one example); `num_shards` enables parallel tokenization shards with
per-epoch reshuffle (`1` keeps deterministic single-thread behaviour, CLM consumers default to 4);
`return_counts=True` returns post-filter article counts to feed `estimate_clm_steps_per_epoch`.
Every CLM script exposes the same four flags so users can switch scripts without relearning:
`--steps-per-epoch`, `--seed`, `--min-article-length`, `--shuffle-shards`. On `--resume <ckpt>`
derive `data_seed = config.seed + initial_step`, so a resumed run sees new article ordering rather
than replaying the first N chunks.

### bert / fnet / tree_transformer drifts, deliberately not harmonized

`src/train/tree_transformer/` looks like a third Pattern-3 package and its README says it "mirrors"
bert. It is **not** folded into the shared bert/fnet scaffold, on purpose: its `finetune.py` has no
`post_training_analysis` and no `ModelAnalyzer` references, and its `pretrain.py` has no
`evaluate_model` — folding it in means inventing config toggles for code that does not exist.

| Drift | bert | fnet | tree_transformer |
|---|---|---|---|
| `finetune.py` `max_seq_length` | **256** | **128** | 128 |
| `finetune.py` `stage1_epochs` / `stage2_epochs` | 5 / 10 | 5 / 10 | **2 / 3** |
| `finetune.py` optimizer `clipnorm` | absent | absent | **1.0** |
| MLM `steps_per_epoch` fallback | `max_samples // batch_size if max_samples else 1000` | same | **`max(1, (max_samples or 10000) // batch_size)`** |

The 256-vs-128 split is the one a shared scaffold is most likely to tidy away. It is pinned by
`tests/test_train/test_bert_fnet/test_finetune_scripts.py::TestArgvToConfig`; harmonizing either
value turns that guard RED.

## `create_callbacks()`

Defined in `src/train/common/callbacks.py`; read it for the parameter docs.

```python
create_callbacks(
    model_name, results_dir_prefix="model", output_root="results", run_dir=None,
    monitor='val_accuracy', monitor_mode=None, patience=15, use_lr_schedule=True,
    analyzer_epoch_frequency=1, include_tensorboard=False, include_terminate_on_nan=False,
    include_analyzer=True, analyzer_config=None, analyzer_start_epoch=1,
    analyzer_on_train_begin=True, analyzer_first_epoch=True,
) -> Tuple[List[Callback], str]      # (callbacks, results_dir)
```

Always included: EarlyStopping, ModelCheckpoint, CSVLogger, and `ModelGraphCallback` (a picture of
the model: `visualizations/model_graph.{png,dot,md,keras}` always, `model_graph_graphviz.png`/`.svg`
with `pydot` and the graphviz `dot` binary, and `saved_model/` when the model can be exported;
`include_model_graph=False` turns it off, and the api passes `analysis_args.figures`). Optional: TensorBoard, TerminateOnNaN
(time-series / probabilistic), the epoch analyzer (off for sub-stages), and ReduceLROnPlateau via
`use_lr_schedule=False` when there is no external schedule. A trainer whose subclassed model exposes
neither `inputs` nor a single build shape passes `model_graph_sample=<a batch>` to get the dataflow
graph as well; without it such a run still gets the layer tree.

**The monitor mode comes from a metric-name TOKEN REGISTRY, never a substring test.**
`train.common.resolve_monitor_mode(monitor, mode=None)` lowercases the key, splits it into
alphanumeric tokens, drops a leading `val`, matches `_MINIMIZE_METRIC_TOKENS` first (so
`val_dice_loss` is a loss, not a Dice coefficient), then `_MAXIMIZE_METRIC_TOKENS`. An unrecognized
name logs a WARNING and falls back to `'min'` — pass `monitor_mode='max'` or add the token, rather
than working around it at the call site. Two rules keep it correct: a Keras
multi-output monitor key embeds the OUTPUT LAYER's name (`val_<output>_<metric>`), so a generic
token like `residual`, `score`, `std` or `variance` in either set would resolve off a layer name
and invert the direction — keep both sets unambiguous; and Keras' own `mode='auto'` is not a
substitute, because it resolves at epoch end by matching a compiled metric object's `.name` and
**raises `ValueError`** when it finds none, which is exactly the multi-output case. Guarded by
`tests/test_train/test_common_callbacks.py`.

## Image classification trainers: required analysis and visualizations

Every image classification trainer follows this pattern. Reference implementations:
`train.api.tasks.image_classification` (the `image_classification` task of `python -m train`). It replaced the ConvNeXt and CliffordNet
classification scripts in plan 0cf2bb0d and uses
only shared helpers; do not write per-trainer plotting code.

**1. Model analysis schedule (the standard).** The epoch analyzer (data-free weight and spectral
analysis, `EpochAnalyzerCallback` through `create_callbacks`) runs

- once before training starts, into `epoch_analysis/epoch_000/` (the untrained model),
- after epoch 1, into `epoch_analysis/epoch_001/`,
- then every N epochs from N, into `epoch_analysis/epoch_NNN/`.

`create_callbacks` gives the first two by default (`analyzer_on_train_begin=True`,
`analyzer_first_epoch=True`); N is `analyzer_epoch_frequency`, and `analyzer_start_epoch=N` puts the
snapshots on N, 2N, ... (the default start of 1 would give 1, N+1, ...). Expose N as
`--epoch-analysis-every N` (default 0 = off; AlexNet and CliffordNet are the precedents) and pass
`include_analyzer=N > 0`. A model that is not built when training starts skips the `epoch_000`
snapshot with a warning; any analysis failure on a built model raises out of `fit` (D-117), so a
run never exits 0 with a snapshot missing. Pass `analyzer_on_train_begin=False,
analyzer_first_epoch=False` only to reproduce an older schedule. The full `ModelAnalyzer` pass
(`run_model_analysis`) still runs once after `fit`, on the best weights.

**2. Visualizations, into `<run>/visualizations/`.**

| File | Written by |
|---|---|
| `training_dashboard.png` | `TrainingDashboardCallback(out_path, baseline_fn=..., title=...)`, appended LAST; redrawn after epoch 1, about 20 times per run, and at the end; includes the epoch-0 baseline and the learning rate |
| `confusion_matrix.png`, `per_class_metrics.png`, `confidence_calibration.png`, `misclassifications.png`, `classification_report.json` | `run_summary.write_classification_figures(vis_dir, x_test, y_test, probs, class_names, ...)` after the best weights are loaded |

Rules that each cost a run once: insert `LearningRateLogger(at_epoch_start=True)` at the FRONT of
the callback list so `lr` reaches `training_log.csv` and the dashboard; pass the dashboard a
`baseline_fn` that measures the untrained model the way the trainer's own loss guard does; give
`write_classification_figures` PROBABILITIES (softmax of the logits for a logits head) in the
order of `y_test`, and `mean`/`std` only when `x_test` is standardized; the loader's
`class_names` supply the labels. A figure that fails logs a warning and does not abort the run;
read `failed` in the helper's return value.

**Not yet conforming.** From a grep for `write_classification_figures` and
`TrainingDashboardCallback` (not an audit), these image classification trainers do not follow the
pattern yet: `alexnet`, `coshnet`,
`mobilenet`, `resnet`, `vit`,
`som_nd_soft/train_cifar.py`. `power_mlp` already writes the
figures and gets the schedule from the defaults whenever its `epoch_analysis` option is on. Bring a trainer up to the pattern when you touch it, and delete it
from this list in the same commit. No test enforces this list.

## What lives in `train.common`

| Symbol | Notes |
|---|---|
| `setup_gpu(gpu_id)` | Memory growth + device selection. Every script supports `--gpu` and calls `setup_gpu(args.gpu)`: it sets `CUDA_VISIBLE_DEVICES` for a specific GPU, or enables memory growth on all of them when `None`. When `CUDA_VISIBLE_DEVICES` is already set, `gpu_id` counts WITHIN that list (`CUDA_VISIBLE_DEVICES=1 ... --gpu 0` runs on physical GPU 1; `--gpu 1` there raises `ValueError`); only when it is unset does `gpu_id` name a physical GPU. `visible_device_for(gpu_id, visible)` is the one rule (D-110). `train/common/gpu.py` is the ONLY module that writes `CUDA_VISIBLE_DEVICES` (census in `tests/test_train/test_common_setup_gpu_respects_visible_devices.py`, D-116): a launcher resolves `--gpu` once with `visible_device_for` (or `child_visible_devices` when it has its own default GPU) and builds each child's environment with `env_with_visible_devices(value)`, never `str(gpu_id)`; a process that must stay CPU-only calls `hide_gpus()`, which returns the value it replaced |
| `create_callbacks(...)` / `create_nlp_callbacks(...)` | See above |
| `resolve_monitor_mode(monitor, mode=None)` | The ONE producer of a checkpoint-selection direction |
| `create_base_argument_parser(description, default_dataset, ..., include_image_size=True)` | For scripts that load through `classification_data`; a trainer of fixed-size datasets passes `include_image_size=False` |
| `create_learning_rate_schedule(lr, type, epochs, steps_per_epoch)` | Cosine / exponential / constant. Defined in `dl_techniques.optimization.schedule` and re-exported here; both paths resolve to the same object |
| `load_classification_data(...)` / `load_split_arrays(...)` / `add_selection_arguments(...)` | The one ingestion path of the labelled-image trainers; see Data loading below |
| `validate_model_loading(...)` / `run_model_analysis(...)` | Round-trip serialization check; full ModelAnalyzer pipeline |
| `create_regression_results(...)` / `create_multi_model_regression(...)` / `create_timeseries_results(...)` | The constructors for `RegressionResults`, `MultiModelRegression` and `TimeSeriesEvaluationResults`. Every plugin in those two families type-checks its input with `isinstance`, so **without these, six plugins were unreachable by construction** — not merely unregistered. Flatten and length-check the prediction pair; the timeseries builder promotes a bare 1-D array on either axis to a batch of ONE (consistent across both axes, so one call means the same thing whichever array it touches) and refuses quantiles without `quantile_levels`, which the plugin needs to label the bands. **No trainer calls these yet** — they are available infrastructure; see the figures section below. Sibling of `create_classification_results`. Tested by `tests/test_train/test_common_evaluation_results.py` |
| `run_summary.run_data_free_analysis(model, sample, labels, history, model_name, run_dir, enabled=True)` | The end-of-run weights + spectral analysis for trainers whose data is not per-image labels (the ConvUNeXt denoiser and segmentation trainers). Never raises; the returned `analyzer` block (`{status, analyzers, error, path, seconds}`) is read back from `model_analysis/analysis_results.json` by `read_data_free_analysis_status`, not taken from the analyzer's return value. After an `ok` read-back it deletes the library's empty `model_analysis/summary_dashboard.png` and adds `removed: ["summary_dashboard.png"]` to the block (absent otherwise), and only while `model_metrics`, `calibration_metrics`, `confidence_metrics` and `weight_pca` of the returned result are all empty: a dashboard a panel has data for is kept. `data_free_analysis_config()` is the one `AnalysisConfig` behind it. The analyzer call runs inside `threadpool_limits(limits=limits)`, scoped to that call; `limits` defaults to `DATA_FREE_ANALYSIS_BLAS_THREADS` = 4 (12 BLAS threads oversubscribed the host: 14.7 to 21.0 s against 6.1 to 6.6 s at one thread on one saved model, D-046; four against one: AlexNet 177.8 s against 381.7 s, a 1.9M-parameter ConvUNext 5.7 s against 5.8 s, plan-2026-10-14T062616-81938e81 D-243). Do not write a per-trainer copy |
| `run_summary.summary_head(config, run_dir, *, params, steps_per_epoch, devices)` | The summary keys the bfunet trainers (ConvUNeXt denoiser, unet, bfcnn) and the ConvUNext segmenter share: the config attributes named in `SUMMARY_CONFIG_KEYS`, `epochs_requested`, the sizes, the three device keys and `image_range` `[0.0, 1.0]` (the CLEAN images' range, not the noisy input, which `--no-clip` leaves unclipped; not `config.json`'s `data_range` string). A new shared fact is added there once; the ConvNeXt reference keeps its own `_summary_head` |
| `TrainingDashboardCallback(..., best_key=None)` / `render_training_dashboard(..., best_epoch=None)` (`classification_viz`) | Opt-in best-epoch marker: pass `best_key="val_loss"` to draw a dashed line and star at the best value so far (the lowest, or the highest when `resolve_monitor_mode` says `max`, e.g. the segmentation trainer's `--monitor val_miou`). `None` draws nothing and leaves the PNG unchanged. A history that carries `miou` / `val_miou` columns (the segmentation trainer's) gets an extra mIoU panel; a history without them draws the same panels and the same PNG bytes as before |
| `discover_megadepth_pairs(root, max_files)` / `split_megadepth_scenes(root, train_split)` / `split_megadepth_pairs(root, train_split, max_train_files, max_val_files)` / `MegaDepthDataset(...)` | MegaDepth RGB+depth pipeline. A `max_files` cap is taken evenly across the scenes; `split_megadepth_scenes` is the scene-disjoint deal (no scene in both splits) as scene entries, and `split_megadepth_pairs` (the legacy trainer) and `train.common.depth_data` (the `depth_estimation` task) both cut their lists from it, so the two cannot drift |
| `compare_runs(a_dir, b_dir, labels, output_dir)` | Two-run comparison; also `python -m train.common.compare_runs A B`. Emits `comparison.md` + curve PNGs |
| `StepCheckpointCallback(...)` | Step-indexed CSV logging, rolling `.keras` checkpoint window, optional periodic ModelAnalyzer, step-loss plots. Pass an external `step_counter` for resume setups. Use instead of a per-trainer step-checkpoint class. A failed `final.keras` save raises; a failed step save is retried at the next interval and `on_train_end` raises naming it after `final.keras` is written (D-183) |
| `set_seeds(seed)` | Canonical seeding (`PYTHONHASHSEED` + `random` + numpy + `keras.utils.set_random_seed`). Every entry point that trains takes `--seed`, defaulting to `DEFAULT_SEED` (42, in `train/common/seed.py`; a module that does not import `train.common` spells it as the literal 42, and the census holds the two equal), and passes it here, never a literal; a script that only evaluates, exports or prepares data is named with its reason instead. `tests/test_train/test_every_trainer_seeds_through_the_shared_helper.py` holds both by an AST call-graph census (D-247 of plan-2026-10-14T062616-81938e81). A fixed seed for a fixed evaluation set (`nam/train_dfsa_ste.py`'s quick eval, the TabM synthetic example) stays, on a private generator when the training stream draws from the same global module (D-248) |
| `seed_generators(model)` (`train.common.seed`) | Every `keras.random.SeedGenerator` of a model, once each (walks `model._flatten_layers()`, reads Keras 3.8's private `Layer._seed_generators`; empty if a release renames it, so a tripwire that uses it counts what it found). The one walk `denoising_homogeneity`, `topolm/live.py` and `power_mlp` share: do not write a fourth |
| `save_config_json(...)`, `prepare_run_dir(config, output_dir=None)` | Run-directory preamble. Raises on failure (`OSError`, or `TypeError` for a value JSON cannot serialize; nothing is written then), never call it inside `try/except`; the same census checks every call of every `run_io` writer (D-177 of plan-2026-10-14T062616-81938e81) |
| `save_training_history_json(history, output_dir)` | Raises on failure (`OSError`, or `TypeError`/`ValueError` for a value `float()` rejects), so a run whose history was not written does not exit 0. Call it AFTER the model save, never inside `try/except`: a failed write then never costs the weights. `tests/test_train/test_a_history_write_follows_the_model_save.py` checks every call site by AST (a save before, none after on the same path, no enclosing `except`); a diverged run that raises before its final save writes the history just before its `raise`. Until D-174 of plan-2026-10-14T062616-81938e81 it warned and returned `None` |
| `default_experiment_name(*parts)` | Underscore-join + run timestamp. A prefix already ending in `_` must be concatenated with the next fragment yourself |
| `log_gpu_peak_memory()`, `setup_mixed_precision(enabled, policy)` | Wrap the optimizer in `LossScaleOptimizer` at the call site for `mixed_float16` |
| `train.common.stats` | `mean_std`, `bootstrap_ci`, `paired_permutation_test`, `format_mean_std` — NaN-tolerant, degenerate-safe. Pass an explicit `rng=np.random.default_rng(SEED)`; `json_numpy_default` serializes numpy scalars for `json.dump` |
| `CIFAR10_MEAN` / `CIFAR10_STD` | Distinct from the OpenAI-CLIP `IMAGE_MEAN`/`IMAGE_STD` in `image_text.py`. Never conflate them |

> **Never run an eager TF op at module scope anywhere under `train/common/`.** It initializes TF's
> eager context and creates a GPU device, so every importer of every submodule — including a bare
> `--help` — allocates a GPU. The package `__init__` re-exports everything, so the cost is tree-wide.

From `dl_techniques` rather than `train.common`: `metrics.depth_metrics`,
`callbacks.depth_visualization`, and `optimization`'s `optimizer_builder()` /
`learning_rate_schedule_builder()` / `WarmupSchedule`.

**Build optimizers through `optimizer_builder()`** rather than `keras.optimizers.AdamW(...)`: it
handles clipping and weight-decay exclusions in the constructor, where Keras requires them. Never
set `optimizer.clipnorm` after construction. Two traps when you adopt it:

- It **renames the clipping keys** — `gradient_clipping_by_value` → `clipvalue`,
  `gradient_clipping_by_norm_local` → `clipnorm`, `gradient_clipping_by_norm` → `global_clipnorm`.
  A literal `"clipnorm"` key is silently ignored, so a naive migration from `AdamW(clipnorm=1.0)`
  **drops gradient clipping with no error and no warning**.
- It **hard-codes `"name": "AdamW"`** against Keras' own `"adamw"` default. The name is the
  optimizer's variable scope — a checkpoint-compatibility consideration for every trainer using it.

## Figures: what `dl_techniques.visualization` offers a trainer, and how to call it safely

The library ships 25 plugin templates. **Prefer the house plotting modules in
`train.common` for the figure families they already own**, and reach for a library
plugin when you need a family nothing local draws (regression residuals, QQ, forecast
bands). `train/common/classification_viz.py` has **outgrown** the library's
classification plugins — `plot_confusion_matrix` bounds the image at `0.62 * n` inches
per panel because 100 classes previously produced a 15585x7571 px file, uses `PowerNorm`
for narrow count ranges, drops cell text below 0.5%, and adds a top-confused-pairs panel
the library plugin does not have. Rewiring a Pattern-1 trainer from the house module to
`ConfusionMatrixVisualization` would regress its figures.

**A plugin needs BOTH halves to be reachable**: a registration, *and* something that
constructs the container its `can_handle` type-checks against. The missing half is almost
always the container. `create_regression_results`, `create_multi_model_regression` and
`create_timeseries_results` exist for exactly that reason — before them, nothing in the
tree constructed `RegressionResults` or `TimeSeriesEvaluationResults`, so the five
regression plugins and `ForecastVisualization` were unreachable by construction and no
`register_template` call could have fixed it. They are reachable now; **as of this commit
no trainer calls them**, so treat them as available infrastructure rather than a live path.

| Want | Do |
|---|---|
| training curves | `generate_training_curves(history, dir)` — the house path, already used by `callbacks.py` and `timeseries.py`. Registers an *instance*. |
| classification dashboard / confusion matrix | `render_training_dashboard` + `plot_confusion_matrix` in `train/common/classification_viz.py`. Pattern 1's default. |
| per-class breakdown, error analysis | register `classification_report`, `per_class_analysis`, `error_analysis` against a `ClassificationResults` |
| regression residuals / QQ / prediction-error | `create_regression_results(...)`, then `prediction_error`, `residuals_plot`, `residual_distribution`, `qq_plot` |
| forecast bands | `create_timeseries_results(...)`, then `forecast_visualization` |
| a domain figure nothing provides | subclass `VisualizationPlugin` in the trainer and `register_template` it — `train/kan/train_kan.py` is the worked example |

Four traps, all measured:

- **`visualize()` swallows exceptions and returns `None`** (`visualization/core.py:508-512`).
  A plugin that raises leaves you with a **missing file and no exception**. Callers that do
  not check the return value will report a successful run with a missing figure. Check the
  return, or assert the file exists — `train/mothnet`'s `_visualize_or_warn` is the house
  pattern for exactly this, and it logs which figure was lost.
- **A template key must equal the class's own `name`.** `visualize` registers the instance
  under `plugin.name` and then re-reads `self.plugins[plugin_name]`, so a disagreeing key
  misses that lookup with a bare `KeyError`. `ErrorAnalysisDashboard` is named
  `"error_analysis"`, **not** `"error_analysis_dashboard"`.
- **`ROCPRCurves` yields nothing without `y_prob`.** Its per-model loop skips such a model,
  its `legend()` then raises, and `visualize` swallows it — so registering it on a
  probability-free model produces an absent figure and nothing else. Every other
  classification plugin degrades visibly instead.
- **Never call `ax.legend()` on unlabelled artists**; this repo runs
  `filterwarnings = ["error::UserWarning", ...]`, so that is a test failure.

For weight transfer use `dl_techniques.utils.weight_transfer.load_weights_from_checkpoint`
(layer-by-layer, from a saved `.keras` model). Not `model.load_weights(..., by_name=True)`, which
Keras 3.8 supports only for legacy `.h5`/`.hdf5` and rejects on `.keras` with
`ValueError: Invalid keyword arguments: {'by_name': True}`.

Keep local: model creation and compilation, domain-specific losses, custom argparse where
`create_base_argument_parser()` does not fit, and the training summary.

## Data loading

**One ingestion path for labelled images.** `train.common.classification_data` serves MNIST,
CIFAR-10, CIFAR-100, Imagenette and ImageNet-1k to every classification trainer, with one protocol: the
SELECTION split (fit validation, early stopping, the best checkpoint) is a held-out slice of
train, and the TEST split never selects.

- `load_classification_data(name, batch_size=, seed=, ...)` returns a `ClassificationData`: three
  batched `tf.data` pipelines (`train_ds` drops the remainder and reshuffles, `select_ds`,
  `test_ds`), the counts, `steps_per_epoch`, an in-memory test subset (`x_fig`, `y_fig`) for the
  figures and the analyzer, `mean`/`std`, `input_shape`, `num_classes`, `class_names` and the
  provenance strings. MNIST, CIFAR and Imagenette hold out `validation_split` of train (seeded
  permutation, `dl_techniques.datasets.vision.splits`); ImageNet holds out `holdout_per_class`
  images per class (`train.common.imagenet`). Imagenette is read from the prepared TFDS records
  (`dl_techniques.datasets.vision.imagenette`, `$TFDS_DATA_DIR`, never downloaded): the 9,469
  train records minus the selection slice are the fit set and the 3,925 labelled validation
  records are the test set; `crop_policy="random_resized_crop"` is the ImageNet recipe (AlexNet),
  `"resize"` resizes the whole image and flips + reflect-pad-crops (BEiT and ET classification).
- `load_split_arrays(name, seed=, ...)` is the same split with no pipeline, for a numpy loop or a
  flattened-input model (PowerMLP, MothNet, SOM, VAE, the logic E1, the MAE script). `index_*`
  give each split's rows in the Keras arrays, to align a second label set.
- **EMNIST is an ARRAY loader, not a dataset name.** `load_emnist_split_arrays(variant, seed=, root=)`
  (same module) returns the same `SplitArrays` for one of the six prepared splits, through the same
  seeded three-way cut `load_split_arrays` applies and the same rows
  `dl_techniques.datasets.vision.emnist.load_emnist` serves (a test holds the two equal for one seed).
  It is deliberately NOT a `DatasetSpec`, not a key of `train.api.data_args.DATASETS` and not in the
  classification table: nothing in that table moved, so `tests/test_train/test_api/test_data_args.py`
  and the one-ingestion-path guard are untouched. Its consumer is `src/train/vae/`, by `--dataset emnist --emnist-variant <split>`.
  The splits are prepared by `python -m train convert emnist` (nothing is downloaded), and the record
  beside them (`mapping.json`) is the one home of the class names and of the statistics.
- `normalize="standardize"` uses the dataset's published statistics, `"unit"` leaves [0, 1];
  `labels="one_hot"` for CapsNet; `channels=3` repeats MNIST's channel; `resize=` upsamples
  (AlexNet); `augment=` is a hook that sees the [0, 1] image BEFORE normalization (the vit D-006
  rule), on every dataset: after the resize for MNIST and CIFAR, after the crop and flip for
  Imagenette and ImageNet (which also need `imagenet_augment=True`). `flip_pad_crop` is the plain
  flip + pad-crop hook.
- **Augmentation has one home, `train.common.image_augment`.** Every op is
  `op(seed, image) -> image` on a [0, 1] `(H, W, C)` image of any size, no `clip_by_value`, all
  randomness from the `int32` seed pair: `random_flip`, `flip_pad_crop`, `random_crop`,
  `random_affine`, `photometric`, `random_erasing` (fill = the dataset mean in [0, 1] space, the
  same as 0 after normalization), `random_dihedral`, `autoaugment` (PIL, a numpy generator from the
  seed; `cifar10` is torchvision's `AutoAugmentPolicy.CIFAR10`: its 25 sub-policies, 10 magnitude bins
  per operation, fill 0, pinned by literals in the test) and `compose`. `build_augment(preset)` returns the loader hook (`as_hook`), `build_op` the
  bare op, `unseeded(op)` an `image -> image` map for a pipeline with no per-element seed (CLIP
  image-text, DTD). Presets: `none`, `flip`,
  `flip_pad_crop`, `cifar_light` (vit), `cifar_autoaugment` (cliffordnet, the paper recipe, with
  `random_erasing_prob`), `photometric` (clip). A seeded hook is `(seed, image, label)`
  (`dl_techniques.datasets.vision.augment_hook.seeded`): the loader gives each element its seed from
  `tf.data.Dataset.random(seed, rerandomize_each_iteration=True)` zipped in BEFORE the parallel map, so
  a run is reproducible from `--seed` and no epoch repeats another. Do not hand-roll a flip, crop or
  colour jitter in a trainer: add the op here with a test in `tests/test_train/test_common_image_augment.py`.
  Left on purpose with their own code: DINO multi-crop, video, detection/COCO, convunext's
  mask-paired flips and imagenet2012's built-in crop and `augment_color`.
- `add_selection_arguments(parser, imagenet=, in_memory=, figures=)` declares the matching flags
  (`--validation-split`, `--holdout-per-class`, `--max-samples`, `--imagenet-root`, `--devkit-dir`,
  `--eval-samples`), all defaulting to `None` so a flag that does not apply to the chosen dataset
  is refused, never ignored.
- The constants (CIFAR-10, CIFAR-100, MNIST, ImageNet mean/std, class names, class counts) live in
  `dl_techniques.datasets.vision.classification` (`DatasetSpec`, `CLASSIFICATION_DATASETS`);
  ImageNet's pair is defined once in `imagenet2012.py`. A trainer imports the names.
- `classification_data._load_raw` is the ONE `keras.datasets` call under `src/train`; a trainer
  test replaces it (`tests/classification_fakes.py`). The one exception, named with its reason in
  `tests/test_train/test_the_image_classification_trainers_share_one_ingestion_path.py`, is IMDB
  text (`rms_variants_train/experiments/e3_tinytransformer_imdb.py`), which is not an image
  dataset.
- **Self-supervised trainers** (dino, BEiT MIM and tokenizer, ET masked completion) take their
  images from `train.common.image_streams.load_image_streams(dataset, ...)` (it returns `ImageStreams`): the same protocol
  (a seeded `validation_split` slice of train is the selection split, the labelled test split is
  scored once after `fit`), the same rows as the classifiers for one seed (Imagenette through
  `dl_techniques.datasets.vision.imagenette.imagenette_examples`, CIFAR-10 through
  `load_split_arrays`), plus a per-sample map before batching: `element_map_fn(image, label)` on
  all three streams, or `indexed_element_map_fn(index, image, label)` on the train stream only
  (`.repeat().enumerate()`, the counter a stateless augmentation keys on; the other two streams
  are then plain), and, for a task whose masks must be a function of the row, `select_indexed_map_fn` and
  `test_indexed_map_fn` (`.enumerate().map` before `.batch` on the finite selection and test streams: the index is the
  0-based row position of the pass, int64, the same on every pass; each is refused beside `element_map_fn`, and absent they leave
  the stream a plain `(image, label)` batch). `stream_seed=None` is the seed of the train shuffle and the train augmentation only
  (`ImagenetteConfig.stream_seed` likewise): `None` means `seed`, `0` is a seed (`is None`, never truthiness), and the split, the
  selection rows and the test rows always come from `seed` (the mask-key rule under `pretrain` below says why). `shuffle_train=False` (default `True`, refused with
  `augment`; `ImagenetteConfig.shuffle` likewise) leaves the train rows in the split's seeded order, a function of `seed` alone where a shuffle also follows TensorFlow's global
  seed: the `dino` probe's bank reads it (plan e3381378 D-095). They use
  `add_selection_arguments(parser, imagenet=False, figures=False)`.
  DINO's per-epoch k-NN probe queries the selection slice, and `KNNEvalCallback.evaluate_split`
  scores the test split once after training (`knn_test.json`).

- **Image and mask pairs for segmentation** (D-074): `train.common.segmentation_data` decodes every image and every mask
  with ONE PIL function (`decode_image`, `decode_mask`, `ImageOps.exif_transpose` applied to both; `tf.io.decode_image`
  ignores the EXIF orientation, and 119 of the 130 SUT-Crack photographs are stored sideways beside upright masks), so a
  pair is never rotated against its mask. A palette PNG is read as its INDICES, a 1-bit PNG as 0 and 255 (so a 1-bit mask with
  `ignore_index=255` is refused before the claim: every foreground pixel would be void), a JPEG, RGB or RGBA mask is refused,
  and a declared class with no pixel in the fit split is refused before `fit` (D-087). A 16-bit grey IMAGE keeps its high byte
  in `image_to_rgb` (PIL's own conversion clipped it to white); mode `F` and a 32-bit `I` outside 0..65535 are refused by name; the resize is bilinear (antialiased, byte-rounded) for the image and nearest for the mask, with no
  padding, so void stays void and no value appears that the file did not hold. `scan_segmentation_folder` (two directories
  joined by file stem) and `read_segmentation_csv` (`image`, `mask` columns) list pairs and refuse an unpaired stem, a file
  listed twice and an image or MASK in both splits; `check_pairs` checks every mask value against the classes and the
  stated `ignore_index` (a mask whose values are exactly 0 and 255 is refused with a pointer at the `mask_threshold` key of the segmentation data configs, which reads an 8-bit grey or 1-bit mask as `value > T` = class 1 in the one decoder (D-016): 2 classes, no `ignore_index`, a palette or 16-bit mask refused, the threshold part of the record, the fingerprint and a resume check);
  `pair_fingerprint` hashes the pair rows in listing order (mask path and size included; `content` also the bytes).
  `train.api.segmentation_args` holds the config classes and runs the listing plus a PIL-only sample of 32 pairs before the
  claim; the loaders check every pair they use before `fit` and log the duration. Pipelines assert their cardinality.
  The train augmentation (`build_segmentation_augment`, presets `none`, `flip`, `dihedral`; D-075) draws ONE flip or quarter turn
  from the element's seed and applies it to the image and the mask stacked as a fourth channel, so a mask that is a function of
  the image stays one; `dihedral` is refused on a non-square size, nothing is padded, photometric ops are absent, and the
  selection and test splits are never augmented. `SegTransformArgs` has `image_size` (an int or `[height, width]`) and `augment`;
  there is no `normalize` key (inputs are in [0, 1], the record stores zeros and ones).
  The compile of a segmentation run is `train.common.segmentation_run` (D-076): stock `SparseCategoricalCrossentropy(from_logits=True,
  ignore_class=)` and `MeanIoU(sparse_y_true=True, sparse_y_pred=False, ignore_class=, name="miou")`, plus `accuracy`, which is the
  stock metric without a void label and `dl_techniques.metrics.void_aware_accuracy.VoidAwareAccuracy` with one (the stock accuracy
  scores each void pixel as wrong). The loss of a run is a mean of per-batch valid-pixel means weighted by images, so `val_loss` is not
  the pooled cross-entropy once the void share differs between batches; `accuracy` and `miou` pool pixels. `SegMetricArgs` has
  `watch_metric` (`val_miou`, a maximum), `watch_mode` and `success_threshold` (null: the task's majority-class baseline); no `top_k`.
  `segmentation_run.segmentation_loss(name, ignore_index, **knobs)` builds the loss `SegLossArgs` (`loss_args`: `name` `ce`, `dice`,
  `ce_dice` or `focal`; `dice_smooth`, `focal_gamma`) names (D-014): `ce` is the stock loss, the other three are
  `dl_techniques.losses.sparse_segmentation_loss` (one value per image, void left out of value and gradient), and
  the `LOSS_KNOBS` table of `api/segmentation_args.py` says which loss reads which knob (a test holds it equal to the builders); a knob the loss does not
  read is refused by key. For a loss other than `ce` `initial_loss_check` returns a null verdict and `TaskTrainer.unjudged_note`
  names the loss in the summary notes.
  Oxford-IIIT Pet is read through `load_oxford_pet_arrays`, the one TFDS seam (byte-equal to the loader of the ConvUNext trainer plan 0cf2bb0d deleted),
  at the ONE version `PET_TFDS_VERSION` (4.0.0) that the pre-claim check also looks for.
- **The `image_segmentation` task** (D-077): `api/tasks/image_segmentation.py` supplies the hooks and nothing else, so the
  sequence is the shared one (D-070). Its config is the classification one with `SegTransformArgs`, `SegMetricArgs` and a
  segmentation `data`; a conformal level is refused. The verdict is `val_miou` (`success_metric`) against the mIoU of
  predicting the majority class of the selection split for every valid pixel (`majority_class_baseline` in the summary:
  `segmentation_run.class_pixel_counts` and `majority_class_baseline`, which reuse the one IoU implementation of
  `train.common.segmentation_viz.class_scores`); the best `val_miou` must be STRICTLY above it, compared in `float32` with a band of
  `segmentation_run.TIE_ULPS` steps (`TaskTrainer.bar_is_met`, D-087: the constant majority model scores the baseline and a bare
  `>=` of `float32` against `float64` passed it in 8 of 20 cases); `metric_args.success_threshold` overrides it and keeps `>=`. The monitor defaults to
  `val_miou`, NOT to the legacy trainers' `val_loss`: the loss Keras reports is a mean over batches of per-batch valid-pixel
  means weighted by images, so it is not the pooled pixel cross-entropy, and the legacy README measured the final weights
  beating the `val_loss` checkpoint in all three seeds. `ImageSegmentationTrainer.analysis_ignore_label` hands the
  void value to the analyzer's per-pixel calibration. A recipe has no `image_size` for file data: the caller states it.
  Figures (D-079): `ImageSegmentationTrainer.figure_callbacks` attaches `segmentation_viz.SegmentationGridCallback` (after
  `EpochLogLine`, before the dashboard; uint8 images of the test pairs held in memory, none without a test split), and `_figures` calls
  `segmentation_figures.write_segmentation_figures` for the best weights after `segmentation_run.confusion_from_dataset`.
  The drawing functions of `segmentation_viz` take `palette` (default the three-colour `PALETTE`) and `ignore_index`
  (default `None`), so the Pet trainer's calls and pixels are what they were; `extended_palette(C)` is additive.
- **Predicting a segmentation run** (D-080): `predictor.load_model` dispatches on `record["task"]`;
  `api/segmentation_predictor.py:SegmentationPredictor.predict` returns `{"masks": [...], "class_names": [...]}` (always a
  list, `uint8`, or `uint16` above 255 classes) at each image's EXIF-applied size, from logits resized bilinearly BEFORE
  the argmax (`resize_argmax`, in pieces of classes); its decoder is `segmentation_data.image_to_rgb`, the training one.
  `python -m train predict` of a segmentation run writes a new directory of `<stem>.png` plus `index.json` last.
  `predictor.input_shape_of(record)` is the model input of either task and `record_beside(path)` reads the record without
  loading the model. `check_model_against_record` compares a functional family (a `module:TABLE` `variants_attr`
  with no class) by its layers: `ModelSpec.observe` (`segmentation_models.observe_convunext`, `observe_accunet`) returns the
  variant-table keys the layers show, or `None` for a model without a layer of the family, and a mismatch is refused (D-088);
  the anchor at that function says what it cannot see. A segmentation run's reload check is `finalize_last_epoch(exact_reload=True)`:
  equal weights and scores within `1e-5 + rtol * max|scores|` (`evaluation.LOAD_RTOL`, one value, no TF32 branch), the
  reloaded model predicting through the in-memory model's own call path (`evaluation._align_predict_path` copies `jit_compile`
  and `run_eagerly`, because `load_model(compile=False)` runs no `compile` and Keras resolves `auto` to XLA on a GPU, while AccUNet's
  `compile` forces it off: D-029), written as `model_loading_check`; a false one makes the status `ok_reload_unverified` and adds a note.

For text use `train.common.nlp`; for MegaDepth RGB+depth pairs `train.common.megadepth`
(yielding `(rgb, y_true)` with `y_true = [disparity, mask]` on the last axis, the disparity
per-map normalized to `[0, 1]`); for image-file denoiser/restoration/matching data
`train.common.datasets.collect_image_paths`. For anything else write local loading.

ImageNet-1k from the extracted `train/<wnid>/` + `val/` layout: `dl_techniques.datasets.vision.imagenet2012.load_imagenet2012`, reached through `load_classification_data("imagenet", ...)` by `train_capsnet`, `train_alexnet` and the `image_classification` task (the `train_resnet`, `train_vit`, `train_cliffordnet` and `train_convnext` scripts it replaced were deleted, plan 0cf2bb0d) (`--imagenet-root` / `--devkit-dir`; val labels need the ILSVRC2012 devkit).

Conformal prediction sets for a trained classifier: `train.common.conformal` (`add_conformal_arguments`, `run_conformal`, `load_conformal_model`) runs one ordered pass over a labelled calibration set, checks coverage on random 50/50 splits, fits the exported threshold on all of it, and writes `conformal.json` plus `conformal_model.keras` (outputs `(logits, probs, in_set)`) into the run directory. `run_conformal` requires `selection_overlaps_calibration`; every trainer now selects on a held-out slice of train and calibrates on the test split, so each passes `False` (the `True` record and its weaker caveat remain for a run that does select on the calibration data). `train_capsnet` and the `image_classification` task (as `train_convnext` did until plan 0cf2bb0d) run it for every dataset and it is OFF unless `--conformal-alpha [ALPHA]` is given (`add_conformal_arguments(parser, on_by_default=False)`). CapsNet emits capsule lengths in [0, 1], so it exports a wrapper that applies `ProbabilityLogits` first. The math lives in `dl_techniques/utils/conformal_classification.py`; the deterministic APS rule it reports is the one `ConformalPredictionSet` (`layers/statistics/conformal/`) runs.

## Scripts that don't use `train.common` callbacks (and why)

| Script | Reason |
|--------|--------|
| `bert/wikipedia/*` | MirroredStrategy distributed training, BackupAndRestore for fault tolerance |
| `blt` | Multi-stage pipeline (entropy pretraining + main training), class-based trainer |
| `models/yolo12/train_multitask` | Per-task callbacks, losses and visualization |
| `tabm` | Custom `TabMTrainer`, not standard Keras `fit()` |
| `lewm` | Dict-shaped inputs (`{"pixels", "action"}`) + add_loss-only training; `EpochAnalyzerCallback` doesn't understand either |
| `hkan` | Three training modes, one of them closed-form least squares with no epochs; `create_callbacks()` always adds early stopping, which would stop repeats at different epochs. The backprop modes hand-assemble `ModelCheckpoint` + `CSVLogger` |

When a new script genuinely cannot use `create_callbacks()`, document the reason in a comment at
the top of its callbacks section. **This table is about CALLBACKS and nothing else — it is not a licence to skip the CLI.** Every
entry point owes a `parse_arguments()` / `main(argv)` whose FIRST statement parses argv, so
`--help` exits 0 with a `usage:` line and allocates nothing. **Exit 0 is not a passing `--help`**:
a script with no parser ignores it, runs its whole job and exits 0 anyway — assert the `usage:`
line, not the exit code.

## Config fields must be live

A declared config field that nothing reads is a knob that silently does nothing — the same class as
a CLI argument `main()` forgets to forward. **Serialization is not consumption**: reaching
`save_config_json` / `asdict` / `prepare_run_dir` and nothing else does not make a field live.
DELETE such a field rather than wiring it, unless a caller actually wants the behaviour.
**Plumbing is not consumption either**: the field's own `--flag`, its keyword in the config's own
constructor (`TrainingConfig(x=args.x)`), a write onto the config (`config.x = ...`, `setattr`), its
name in a CLI-to-config map, a range check of it alone in `__post_init__` and a log line or JSON dump
only fill, check or report it; a keyword argument merely named like it (`f(x=OTHER)`) is not a read
of it; and a test that reads it is not the program reading it. That is how
ResNet's `label_smoothing` and `--monitor-every` shipped dead.
`tests/test_train/test_config_fields_are_live.py` enforces this for the classes in its `REGISTERED`
list, searching `src/` only. `self.x` counts only inside the config class or its bases. It follows
the config one call into a `src/` function it is handed to (`prepare_run_dir(config)`), on the
branches that call reaches, and a field read by a reader that never imports the class is declared
with that reader (file and function) in `READ_BACK_FROM_THE_SAVED_CONFIG` or
`READ_BY_A_READER_THAT_DOES_NOT_IMPORT_THE_CLASS`. Add a row when you add a config class; never add
an exemption to green a newly dead field.

## Front door: `train.api` (`python -m train`)

`src/train/api/` is a key=value command line and a Python function over strict configs, beside the
per-model scripts (usage, keys, run directory, resume, `predict`, `export`, exit codes:
[`README.md`](README.md)). It has eleven tasks, `image_classification`, `image_segmentation`, `image_denoising`, `pretrain`,
`time_series_forecasting`, `depth_estimation`, `language_model_pretraining`, `text_classification`, `beit_tokenizer`, `dino` and `object_detection` (`python -m train list_tasks` prints them), each
a `TaskTrainer` subclass in `api/tasks/` (`api/trainer.py:TaskTrainer` holds the hooks and the shared sequence). The
classification task calls the same `train.common.classification_run` helpers as `train.convnext.common` (deleted, plan 0cf2bb0d) did, in the same order.

**Adapter rules, as shipped.** Each names its code home and a test that fails when the rule is broken (`file`::`test`); a rule no test holds is not listed.
- **Hooks, never stages.** A task is a `TaskTrainer` subclass (`api/trainer.py`) that overrides every name in `REQUIRED_HOOKS`: `tests/test_train/test_api/test_task_trainer.py`::`test_a_task_that_forgets_a_required_hook_is_refused_when_built_and_the_hook_is_named`. It overrides none of `run`, `_resolve`, `_callbacks`, `_summary_head`, `_notes`, `_refuse_before_the_claim`, pinned for six tasks only: `test_the_task_does_not_name_a_stage` in `test_pretrain_task.py`, `test_forecast_task.py`, `test_depth_task.py`, `test_language_model_pretraining_task.py`, `test_text_classification_task.py`, `test_beit_tokenizer_task.py`.
- **A family trains only its `ModelSpec.tasks`** (`registry.parse_model_name`, D-072 below): `tests/test_train/test_api/test_denoising_families.py`::`test_a_denoising_family_is_refused_under_another_task`.
- **Every key is a field, every field is read.** A key is a field of a `StrictConfig` group (`api/config.py`), an unknown one refused by its dotted path: `tests/test_train/test_api/test_strict_config.py`::`test_an_unknown_key_names_its_dotted_path_and_suggests_a_sibling`; a field production never reads fails `tests/test_train/test_config_fields_are_live.py`::`test_config_declares_no_field_it_never_consumes` (its `REGISTERED` rows).
- **A refusal is a `ConfigError` before the claim.** A request refused without loading data raises `ConfigError` (a `DLTrainError`: exit 2, no traceback) before the run directory is claimed: `tests/test_train/test_api/test_a_bad_request_is_refused_before_the_run_is_claimed.py`::`test_a_wrong_request_is_a_config_error_and_leaves_out_unclaimed`, `tests/test_train/test_api/test_the_cli_exit_codes.py`::`test_a_config_error_exits_two_with_the_message_and_no_traceback`.
- **Optimizers through `api/optim.py` only**, which calls `dl_techniques.optimization.optimizer_builder`; no module under `api/` names `keras.optimizers`. `optim_args.clipnorm` becomes `gradient_clipping_by_norm_local`, `optim_args.global_clipnorm` `gradient_clipping_by_norm`, both together are refused: `tests/test_train/test_api/test_the_api_source_rules.py`::`test_the_api_source_obeys_the_rule[no_direct_optimizer]`, `tests/test_train/test_api/test_optim_mapping.py`::`test_clipnorm_clips_each_variable_and_not_the_whole`, `test_global_clipnorm_clips_the_whole_and_not_each_variable`, `test_both_clips_together_are_refused`.
- **The checkpoint direction comes from the metric name.** `metric_args.watch_mode` left at `auto` is set by `train.common.callbacks.resolve_monitor_mode` (`api/args.py`): `tests/test_train/test_api/test_auto_resolution.py`::`test_watch_mode_is_read_from_the_metric_name`, which checks the mode of three metric names and not the call, so a hand-written rule that agrees on those three passes it.
- **The help path stays light; the source rules hold.** No module under `api/` imports TensorFlow, Keras, yaml, `train.common` or `dl_techniques.models` at module scope, holds an `if __name__` block or a broad `except`, and `cli.py` catches only `DLTrainError`: `tests/test_train/test_api/test_the_api_source_rules.py`::`test_the_api_source_obeys_the_rule` (one parameter per rule), `tests/test_train/test_api/test_cli_help_allocates_nothing.py`::`test_the_help_of_every_command_and_task_leaves_no_heavy_library_in_sys_modules`.
- **Every family declares a `TransferSpec`** (`ModelSpec.transfer`, read by `init` in `api/init_from.py`): `tests/test_train/test_api/test_init_from_families.py`::`test_every_row_declares_a_spec`.
- **A record kind is a row of every table.** A task is known to `load_model`, `predict` and `export` only with a row in every table of `predictor.TASK_TABLES`: `tests/test_train/test_api/test_a_third_task_record_dispatches_by_table.py`::`test_the_real_tasks_have_a_row_in_every_table`, `test_a_task_missing_from_a_table_is_refused_naming_the_known_tasks`.
- **A seam of the shared sequence does nothing unless a task overrides it** (`TaskTrainer.compile_options`, `selection_start_epoch`, `config_stamps`, `fit_kwargs`, and the export seams `ExportRule.sample` and the rank sentence of `exporting._input_spec`): `tests/test_train/test_api/test_the_sequence_seams_default_to_nothing.py`::`test_the_hook_defaults_are_nothing`, `test_the_tflite_check_feeds_the_random_float_batch_it_always_fed_when_no_sample_is_given`, `test_every_earlier_tasks_input_spec_sentence_is_the_one_it_always_was_and_the_text_rank_names_its_own`.

- **Where the sequence lives** (D-070): `api/trainer.py:TaskTrainer` is the hooks, `run` (resolve, claim, lock,
  device) and the summary pieces; `api/run_sequence.py` is the sequence once the directory is claimed (`execute` and
  the stages `announce`, `load_data`, `build_model`, `epoch_zero`, `train_or_restore`, `report`); `api/resume_decisions.py`
  is what a resume refuses, proves and restores; `api/fit_callbacks.py` builds the callback list (`TaskTrainer._callbacks`
  is its one-call seam). `fit` and the diverged run's history write stay in
  `train_or_restore` because the history-write census wants them in one function.
- **One table drives dispatch and help**: `api/cli.py:COMMANDS` plus `api/registry.py:TASKS`.
  `convert <dataset>` is a `COMMANDS` row that imports `api/convert.py` only when it runs (D-005, D-017): the dataset
  logic (id decoding, class mapping, rasterizing) lives in `dl_techniques/datasets/vision/<dataset>.py` (numpy and PIL
  only), `convert.py` holds the command (keys as a `StrictConfig`, the output rules, the manifest, the CSVs). Its rules:
  `out` never inside or around `root`, only an empty directory or an earlier output of the same command, no deletion call
  (the source-rules guard), a resume that changes `root`, `mapping` or `k` refused by key, and a mask written to `.tmp`
  then `os.replace`d. `ade20k` and `coco` share `_open_out`, `_run_tasks` (a windowed pool that appends each record to the manifest as it arrives), `_save_mask`, `_unusable` and `_write_outputs`; a third dataset reuses them, not a copy.
  `emnist` is a third dataset and shares only `_check_roots` (`allow_inside=True`, its one deviation: its source is six
  files at the top level of `root`, so a fresh subdirectory of it collides with nothing, where a release tree must keep
  the strict rule; `out == root` stays refused) and `_write_text`. It does NOT use the per-image manifest, `_run_tasks`,
  `_save_mask`, `_unusable` or `_write_outputs`: it writes six whole arrays, and its resume key is each source file's
  sha256, recorded by `datasets/vision/emnist.py:convert_emnist` in the `mapping.json` beside them (`_open_out` would
  compare a header of mask keys it does not have). It is the one dataset whose `variants` key is a string, checked inside
  `_convert_emnist` against `EMNIST_VARIANTS` — the split names' one home, which `convert.py` may not import at module
  scope — so a typo is a `ConfigError` and not a traceback, before anything is created.
  `cli.main(argv) -> int` registers the built-in families and tasks itself (`train.api.main([...])`
  from Python and `python -m train` are the same), and `__main__.py` is only
  `sys.exit(main(sys.argv[1:]))`. A new task is a `TaskSpec` row in `api/tasks/__init__.py` (strings,
  imported on use), and a new family a `ModelSpec` in `api/recipes.py`.
- **`ModelSpec.tasks`** (D-072; the rule and its test are in Adapter rules above): `registry.parse_model_name(name, task=)`
  refuses in both directions, before the variants table is imported, and `TaskTrainer.run` passes its `task` as its first
  act; `load_model` refuses a record whose family does not train the record's task. `ModelSpec.stride` (an int, or
  `"module:callable"` of `f(variant, model_args) -> int`, or `None` for the classifiers) is the multiple each side of a
  segmentation `image_size` must be; `api/segmentation_models.py` holds the adapters (`convunext`, `accunet`, and the
  backbone families `resnet_seg` and `convnext_seg`: the classifier's factory with `include_top=False` plus one
  single-map `SegmentationHead`, D-012 of plan 98b866fb), `check_image_size`, the recipes (`CONVUNEXT`, `ACCUNET`,
  `RESNET_SEG`, `CONVNEXT_SEG`) and the specs. `recipes.register_builtin_models` registers the eight classifiers, the
  four segmentation families (D-077; step 23 held them back until a task and a recipe existed), the five denoising
  families (`api/denoising_models.py:builtin_denoising_models`) and the two pretrain families
  (`api/pretrain_models.py:builtin_pretrain_models`) and the seven forecasting families
  (`api/forecast_models.py:builtin_forecast_models`) and the one depth family
  (`api/depth_models.py:builtin_depth_models`) and the one language-model family
  (`api/text_models.py:builtin_text_models`, which also builds the two text-classification families, `bert` and `gpt2`) and the one tokenizer
  family (`api/tokenizer_models.py:builtin_tokenizer_models`) and the one dino family (`api/dino_models.py:builtin_dino_models`) and the one detection family (`api/detection_models.py:builtin_detection_models`), so a guard that walks
  `registry.MODELS` meets 33 families (8 + 4 + 5 + 2 + 7 + 1 + 1 + 2 + 1 + 1 + 1, counted by `len(registry.MODELS)` after `register_builtin_models`, never typed from this line) and reads `ModelSpec.tasks` to tell them apart. The backbone families read the
  classifiers' own variants tables and are checked by `ModelSpec.observe` (a family with an `observe` is checked by its
  layers even when its table lives on a class), and the adapter passes EVERY setting of `SegmentationHead` (its defaults
  changed once with another session's commits; a test fails when the head gains a knob).
- **`task.json` is schema version 2 and per task** (D-073): `predictor.RECORD_KEYS[task]` and `DATA_KEYS[task]`; a
  classification record equals a version 1 record but for `schema_version`; a segmentation record has `input_size`,
  `ignore_index`, `mask_threshold`, `output` and no `input_shape`; a denoising record has `channels`, `size_multiple`,
  `data_range` and `output`, and no class, statistic or input size; a forecasting record (the fourth kind) has `lookback`,
  `horizon`, `channels`, `value_cols`, `time_col`, `scale_floor`, `head`, `quantile_levels`, `point_index`, `decode`, `data_format` and
  `data_sha256` and no class, statistic or input size, and a resume compares its `DATA_KEYS` (the window, channels, columns, scale
  floor and source) and nothing about the head; a depth record (the fifth kind) has `input_size` (the size the model is built at),
  `channels`, `normalize` (`imagenet`) and `output` (`relative_disparity`), and a resume compares the first three; a pretrain record (the
  sixth kind, plan 5c6cc105 D-009) has `input_size`, `channels`, `normalize`, `mean`, `std`, `patch_size`, `tokenizer` (the sha256 of
  the tokenizer file, null for `et_mim`) and `output` (`patch_embeddings`), and a resume compares the seven before `output`; a language-model record (the seventh kind, plan 7806a290) has `seq_len`, `encoding`, `n_vocab`,
  `vocab_size`, `eot_id`, `pad_id`, `tokenizer` (the digest of the tokenizer's fields and file hashes), `tokenizer_files` and `output`
  (`next_token_logits`), and a resume compares `seq_len`, `encoding`, `vocab_size` and `tokenizer`; a text-classification record (the eighth kind) is the
  language model's with `cls_id`, `class_names`, `layout` (`cls_head_pad`: `[CLS]`, the head of the document, pad) and `output` (`logits`),
  and a resume compares the same four and `class_names`; a tokenizer record (the ninth kind, plan fa94f59c D-044) is the pretrain record's geometry and
  scaling with `num_embeddings` in place of the tokenizer's hash and `output` (`code_ids`), and a resume compares `input_size`, `channels`,
  `normalize`, `mean`, `std` and `patch_size` (not the codebook, which the request holds); a dino record (the tenth kind, plan e3381378) is the tokenizer's geometry and scaling with
  `n_local_crops`, `dino_out_dim` and `embedding_dim` in place of the codebook and `output` (`cls_embeddings`), and a resume compares `input_size`, `channels`, `normalize`, `mean`, `std`, `patch_size`
  and `n_local_crops` (not the head's width or the embedding's, which the variant and the request hold). A new task is a new row of both tables and a
  builder, not a null in the old record. Version 1 has no reader: `older_record_reason` is the one sentence, said by
  `check_record` (predict, export), `refuse_old_record` (`resume_decisions.resume_point`, first) and `export`
  (`tests/test_train/test_api/test_task_json_schema_v2.py`::`test_a_record_of_version_1_with_every_key_valid_is_still_refused_there_is_no_reader`).
- **The `image_denoising` task** (plan d483ffab): `api/tasks/image_denoising.py:ImageDenoisingTrainer` supplies hooks and no
  stage. Its groups (`DenoisingData`, `DenoiseTransformArgs`, `DenoiseMetricArgs`, `DenoiseLossArgs`, `DenoiseOptimArgs`) are in
  `api/denoising_args.py` (they cannot live in `api/args.py`, whose seven groups `tests/test_train/test_api/_groups.py` pins); the
  five families, their per-family refusal tables (`REFUSED`, `FORCED`, `ALLOWED`, held equal to the factories' signatures by
  `signature_census`), recipes and `compile_options_for` are in `api/denoising_models.py`; `DenoisingPredictor` and the export
  refusals (`EXPORT_REFUSALS`) are in `api/denoising_predictor.py`. The data pipeline, the held-out and metric pieces and the
  homogeneity instrument are `train/common/denoising_data.py`, `denoising_run.py` and `denoising_homogeneity.py`; they import
  TensorFlow, so `train.api` imports them inside functions only. `denoising_run` owns `expected_input_psnr`,
  `expected_noise_variance`, `add_awgn` and `psnr_per_image`, which `bfunet/common.py` and `eval_psnr_vs_noise.py` import
  (one implementation). Decisions with anchors: the stateless noise kinds (D-008), `data.noise_clip` false (D-009), the
  selection window (D-013), the homogeneity rules (D-015), the stamps (D-011). The user-facing description, with the measured
  gate and parity numbers, is in [`README.md`](README.md).
- **`ExactLeakyReLU` in the denoisers has a float32 branch, and why** (D-021, D-039 of plan 3a8319ef). `denoising_models._activations` builds
  `ExactLeakyReLU(negative_slope=LEAKY_RELU_SLOPE)` (a raw `keras.layers.LeakyReLU` is a census row whose pin only shrinks, and
  `denoising_homogeneity._activation_layer_problem` lists the class among the homogeneous ones). `ExactLeakyReLU.call` runs the stock
  op (`super().call`) when the input is float32 and `exact_leaky_relu` (`where(x > 0, x, s * x)`, exact at float64) for every other dtype.
  The `where` form lowers to GREATER, MUL and SELECT_V2 in a tflite file, which the default XNNPACK delegate does not take, so the
  graph of a U-Net split into 28 (`bfunet`) and 15 (`bfconvunext`) delegate partitions instead of 1, and a fixed-shape file read at
  another size crashed the interpreter (exit -11 in `xnn_invoke_runtime`) where the stock graph returned wrong numbers; the float32
  branch emits one LEAKY_RELU, bit-equal to the `where` form at float32 (tested over 300,000 points) and to the base tflite file. Do not
  make the layer one code path again, and do not swap in `maximum(x, s * x)` (it lowers to LEAKY_RELU but its gradient at 0 is 1).
- **Three seams of the shared sequence, and two fields of `Evaluation`** (D-004 for the two fields, D-011 for the stamps, D-012 for the compile options, D-013 for the selection start). A task that
  overrides none of them (the classification and segmentation tasks) runs the code it ran before (no-op defaults: Adapter rules above; the test file
  also has a positive arm for an override; the three goldens of the plan compared EXACT after every shared edit):
  `TaskTrainer.selection_start_epoch(config)` is the 0-based epoch from which the checkpoint saves and `EarlyStopping` counts
  (read once by `fit_callbacks.build_callbacks`; `run_summary.best_epoch` takes it as `first_epoch`, or the summary would name a
  best epoch no file holds); `TaskTrainer.compile_options(config, spec)` is spread into the ONE `compile` call of
  `run_sequence`, and may not name `optimizer`, `loss` or `metrics`; `TaskTrainer.config_stamps(config, spec)` returns top-level
  keys for `config.json`, called by a fresh run only, and `run_dir.write_resolved` refuses a key the file already holds.
  `Evaluation.extras` is merged into `results_summary.json` after every other key and a key already present raises `ConfigError`;
  `Evaluation.failed_checks`, when non-empty, makes `success` false, writes `success_blocked_by` and exits 1 with the training
  kept (a hook for post-fit summary keys was rejected: it would read state the task stashed on `self`). `ModelSpec.properties` is
  a tuple of distinct names from `registry.KNOWN_PROPERTIES` (only `"bias_free"`): a promise a task reads and verifies, and
  nothing in the shared sequence switches on it. `DataFacts.num_classes` and `AutoContext.num_classes` are `Optional[int]` (`None`
  means no classes; do not pass a stand-in), and `AutoContext.epochs` carries the epochs the run will train (nothing but the
  denoising groups reads it).
- **The `pretrain` task** (plan 46e5318f): `api/tasks/pretrain.py:PretrainTrainer` supplies the ten required hooks (`REQUIRED_HOOKS`)
  and `fit_kwargs`, `resume_stream`, `bar_is_met`, `figure_callbacks`, `run_analysis`, `summary_fields`, `recipe_notices` and the
  rest of the optional ones, and no stage. The FAMILY chooses the method (`pretrain_models.METHOD_OF`: `et_mim` is
  `et_masked`, `beit_mim` is `beit_mim`; renamed from `energy_transformer` and `beit` with no alias, plan 5c6cc105 D-002), so there is one task and no `method` key (an earlier design had `pretrain(method=...)`; the model name selects it here, D-006). The groups (`PretrainData` with the four mask keys, `PretrainTransformArgs`, `PretrainMetricArgs`) are in
  `api/pretrain_args.py` (they cannot live in `api/args.py`, whose seven groups `_groups.py` pins, and classification's `MetricArgs`
  holds a `top_k`); the adapters `create_et` and `create_beit` (a built model of `[image, mask]`, `num_classes` refused when not
  `None`), the refusal tables `ALLOWED`, `REFUSED`, `SUPPLIED` and `TASK_KEYS` (held equal to the factories' signatures by
  `signature_census`, the denoising pattern), the two recipes and `builtin_pretrain_models` are in `api/pretrain_models.py`; the data
  wrapper `train/common/pretrain_data.py` (`PretrainBatches`, `load_pretrain_batches`, `derive_stream_seed`, `masked_code_ids`,
  `TokenizerUsage`) and `train/common/pretrain_run.py` (the loss, `ConstantPredictor`, `constant_baseline`,
  `MIN_TOKENIZER_PERPLEXITY`, `checked_tokenizer_usage`, `epoch_zero_val_loss`) import TensorFlow, so `train.api` imports them, and
  inside functions only (the legacy `train.energy_transformer.common` and `train.beit.common` that used to import them were deleted by plan 0cf2bb0d); `train.bfunet` is never imported. The
  mask reaches the loss only as `sample_weight` (no custom `train_step`, the repo rule): ET `N / n_loss` on the loss patches, BEiT
  `mask * N / max(n_masked, 1)` (D-008), so `val_loss` is the mean over examples of the per-example masked-token cross-entropy.
  The bar (D-009): `success_value` is the minimum `val_loss` of the window, `success_threshold` is `min(baseline, epoch-zero
  val_loss)`, `bar_is_met` is STRICTLY below in float32 (the base class's `>=` reads a loss backwards; a constant model equals the
  baseline and must not meet it). The baseline is `model.evaluate` of a constant Keras model under the run's own compile on the
  fixed select stream, measured in `build_data` (a resume does it again), and the epoch-zero term is read from the fit sidecar in
  `evaluate_and_report`, never from a trainer attribute (a resume never evaluates the untrained model). The BEiT tokenizer key is
  read by the task (the resolver strips it; the adapter refuses it): the path is checked before the claim, the grid is proved by a
  forward pass at build time against the patches' grid, never the tokenizer's own, and a perplexity below 64 effective codes is
  refused (D-007, D-019; do not lower the floor, move it only with a measurement of a third tokenizer). ET keeps its global gradient
  clip: `recipes.require_global_clip` (called by `pretrain_models.resolve_pretrain_args` and the `energy_transformer` classifier's resolver) refuses `optim_args.global_clipnorm=null` by name, and the recipes carry `global_clipnorm`, never a
  literal `clipnorm` (a per-variable clip leaves the global norm unbounded). Two additive keywords on legacy-shared code serve it: `classification_run.finalize_last_epoch(sample=None)` (the load check's
  input used as given; a model of two inputs has a stream of `((image, mask), target, weight)` and no `x_fig`, so the two legacy
  branches, `select_ds.take(1)` and `x_fig`, cannot build it; `None` keeps them byte for byte; the caller cuts the sample to
  `LOAD_CHECK_SAMPLES`) and `EnergyTraceCallback(skip_header_if_file_exists=False)` (a resumed run's new callback appends to the file
  the first process began and writes no second header; the default keeps the legacy trainers' header per process). The trace is
  attached by `figure_callbacks`, the one hook that receives the directory (`extra_callbacks` does not), into
  `visualizations/energy_trace.csv`, with `skip_header_if_file_exists` true on a resume. Decisions with anchors: the two seams
  (D-003, D-004), the mask keys (D-005), the tokenizer (D-007, D-019), the loss weight and the auto mask counts (D-008, D-018), the bar
  (D-009), the trace and `finalize_last_epoch` (D-010), the recipe notices (D-012); the record, `predict`, `export` and `init` are plan
  5c6cc105's (D-003, D-008, D-009, D-023, D-024). The user-facing description,
  with the measured numbers, is in [`README.md`](README.md).
- **Two more seams, for a task whose stream does not end** (plan 46e5318f; five of this kind with the three above; each a no-op by default, proven in
  `test_the_sequence_seams_default_to_nothing.py` and `test_the_stream_contract.py`, with the goldens EXACT after every shared edit).
  `TaskTrainer.fit_kwargs(config, data)` (default `{}`) is called once in `load_data`, after `input_check` and before the model is
  built, and stored on `Run.fit_options`; `train_or_restore` spreads it into the ONE `fit` call after the five arguments every task's
  `fit` has (`x`, `validation_data`, `epochs`, `callbacks`, `verbose`). `run_sequence._checked_fit_options` refuses, each as a
  `ConfigError` that carries the claimed-run note: a result that is not a mapping; a name the sequence owns (`x`, `y`,
  `validation_data`, `validation_split`, `epochs`, `callbacks`, `verbose`, `initial_epoch`); a `steps_per_epoch` that is not a plain
  int (a bool is not) equal to the data object's `steps_per_epoch` (the schedule, the backup arithmetic and `settle_backup` count epochs of that
  length); a `validation_steps` that is not a plain int equal to the cardinality of the data object's `select_ds` (Keras keeps ONE validation
  iterator, so a shorter count scores another part of the stream each epoch and `val_loss` drifts; judged only against a `select_ds` of known
  length); and a `train_ds` of infinite (-1) or unknown (-2) cardinality with no `steps_per_epoch` (Keras 3.8 loops `while True` on an
  epoch with neither, and cannot size one from a stream that does not state its length): the message says `fit_kwargs` and
  `steps_per_epoch`. A data object with no `cardinality`
  is skipped. Do not pass `steps_per_epoch` for every task to make it uniform; it changes the `fit` call of the three older tasks.
  `TaskTrainer.resume_stream(config, data, completed_steps)` (default `None`) is called once by `_resumed_data` in `load_data`,
  directly after `resume_decisions.settle_backup_pair`, and only by a resume that trains (never a fresh run, never a
  reporting-only one); `completed_steps = resume.start * steps_per_epoch + (resume.batch + 1 if resume.batch else 0)`, the formula
  `resume_state._inspect_copy` checks against the copy's optimizer steps, and the SETTLED count (a torn latest copy sends the run back
  one epoch there, so the count read before `settle_backup_pair` is a whole epoch too high; do not move the call into
  `build_data`). A returned object replaces `run.data`; one whose `steps_per_epoch`, `n_train`, `n_select`, `n_test` or `fingerprint`
  differs from the data it replaces is refused by field (`ConfigError`), because `fit_options`, the schedule and
  `check_data_unchanged` were made against the original. `TaskTrainer.resume_order` (a class variable, default `None`) is the clause
  that says what a resume does to the data order, for the summary's resume note and, through `config.resume_help(order=)`, the help of
  `resume_interrupted`: the default text is the older tasks' ("replays epoch 0's"), a task whose `resume_stream` trains on another
  stream sets it (`pretrain`, `time_series_forecasting`, `depth_estimation`, `beit_tokenizer`, `dino`, `language_model_pretraining` and `text_classification` do). `resume_help(backup=)` is the
  help's clause on `checkpoint_args.backup_every_steps`: the default (`config.BACKUP_HELP`) says the key bounds the lost
  work, and `depth_estimation`, which refuses the key, passes a clause saying so. Both hooks have eight users today, `pretrain`,
  `time_series_forecasting`, `depth_estimation`, `beit_tokenizer`, `dino`, `object_detection`, `language_model_pretraining` and `text_classification`, the last two of which continue
  the stream at the settled step instead of deriving a seed. `TaskTrainer.resume_stream_exact` (a class variable, default `False`) says that a
  resume from a copy taken inside an epoch reads the batches the unkilled run reads next, because `resume_stream` returns the SAME stream
  at the settled step; two tasks set it today, `language_model_pretraining` and `text_classification`, and a task that derives another stream or replays epoch 0
  must leave it `False`. Four sentences choose their wording from it: `config.BACKUP_HELP_EXACT` (the `backup=` clause of
  `resume_interrupted`'s help) and `args.BACKUP_EVERY_STEPS_HELP_EXACT` (the help of `checkpoint_args.backup_every_steps`, given through
  the config class's `HELP_OVERRIDES`, which `cli._field_help_lines` reads) are declared by the task's config, the `Resume:` line by
  `resume_state.StepBackupAndRestore(exact_stream=)`, which `fit_callbacks` hands the flag, and the summary's note by `TaskTrainer._notes`;
  `test_the_sequence_seams_default_to_nothing.py` compares each earlier task's four sentences with their text before the flag and holds the
  helps equal to the flag for every task (D-050 of plan 7806a290).
- **A sixth seam, for a per-variable learning rate** (plan 9c7b9096; a no-op by default, proven in
  `test_the_sequence_seams_default_to_nothing.py`, with the goldens EXACT after the shared edit).
  `TaskTrainer.optimizer_options(config, model)` (default `{}`) is called ONCE in `run_sequence`, after the model is built and,
  under `init`, the source's weights are copied, and its result goes to `build_optimizer_and_schedule(..., options=)`, the one builder, so the schedule
  and clip rules stay in one place. The keys are a closed set, `optim.OPTION_KEYS` (only `lr_multipliers`, a mapping of variable
  path to multiplier). An unknown key, a bad entry (`lr_multiplier_problem`, the optimizer's own rule) or a non-empty table with an
  optimizer other than `adamw` is a `ConfigError` naming it, raised after the claim because the table names the built model's
  variables; an empty mapping or an empty table leaves the builder's config as it was. Do not build an optimizer in a task, and do
  not spread the options into `compile`. `depth_estimation` is its one user (the DPT head at 10x from a pretrained start).
- **`init`: a run from an earlier run's weights** (plan 0fd54b91; the user-facing rules and the refusal messages are in
  [`README.md`](README.md)). The engine is `api/init_from.py`, which imports no TensorFlow, Keras or numpy at module scope:
  `read_source` before the claim (files, record, task and family pair, `fixed` geometry, input scaling, pins, any grid change
  a position rule refuses, sha256; a cross-task patch pin other than the recipe's is a run.log notice, plan 5c6cc105 D-055, D-053),
  `transfer`
  after it, in `run_sequence.build_model` on a fresh run only (`plan_transfer`, `check`, `apply`: complete-or-raise in both
  directions, nothing assigned before every check passed), and `recorded_init` on a resume, which reads the run's own `task.json`
  and never the source. Weights are keyed by their path relative to the model: one leading component is dropped when it is the
  model's root, `<model.name>/` wherever a path has it or the component every weight shares (D-030, D-045); never normalize
  another one. `AutoContext.pinned` carries the pins and only `recipes.merge_model_args` reads it.
  - **`TransferSpec` per family.** `registry.TransferSpec` and `registry.CrossTask` (frozen dataclasses, standard library only, so
    the help path stays light, D-032) are declared on each `ModelSpec` as `transfer=`: `head` (path prefixes of the final layer),
    `resample` (a regex the whole weight path must match, to a rule of `init_from.RULES`: `vit_pos_bicubic`, `beit_relpos_cubic`, or
    `et_pos_refused`, which only refuses; plan 5c6cc105 D-005), `grow` (a regex of the depth-indexed blocks a
    deeper variant adds), `pinned` (factory arguments the target takes from the source's `used.model_args`, or from a source of
    another task the keys its record holds, plan 5c6cc105 D-036), `fixed` (`channels`, `lookback`, `horizon`, `input_size`,
    `patch_size`, `vocab_size`, `tokenizer`, `num_embeddings`: refused before the claim), `sources` (`(task, family)` of another task to a `CrossTask`: the target `prefix`, the dropped source head `drop`, the `rename` (`(regex, replacement)` pairs applied to a kept
    source path after the drop and before the prefix: a dino block is a vit layer, plan e3381378 D-069) and the `view` (the attribute of the loaded source whose weights ARE the source: a dino training
    model holds a student and a teacher at every path, so its view is `student`, D-068)), `positional` (top-level components whose weights pair by order, xlstm only, D-031) and `policy` (`{key: reason}` for the keys of `fixed` a
    family holds although every weight would copy, the tokenizer's image size: the refusal then says "holds <key> to the source's by policy" and gives the reason, plan fa94f59c D-066).
    `transfer_reason` is gone (plan 5c6cc105 D-011), and a `None` spec, left
    to test fixtures, gets one generic refusal. `ModelSpec` does not enforce the declaration (Adapter rules above)
    (D-033): `tests/test_train/test_api/test_init_from_families.py` does, and builds each row's smallest variant (its `VARIANT`
    table) at the source geometry and at every change the spec names, requiring the engine's verdict to be the declared one, so a
    new row adds its variant there. It checks every row twice at the source geometry: after `clear_session`, and in the production
    order (the target built first, then the source's saved archive loaded beside it, its head naming a weight), the latter also
    for one change of each kind and every cross-task pair.
  - **Two hooks.** `TaskTrainer.init_identity(config, context)`, before the claim and without TensorFlow, returns the record keys
    this run will write about its input (`channels`, `lookback`, `horizon`, `normalize`, `data_range`, `input_size`, `patch_size`, `vocab_size`,
    `tokenizer`, `num_embeddings`; those its record has), which `read_source` compares with the source's record; the base class refuses `init` naming the task
    (every built-in task overrides it; pretrain's reads the RESOLVED size and patch, plan 5c6cc105 D-037, and the tokenizer's also the resolved codebook size, plan fa94f59c D-050). `TaskTrainer.init_overlap(source, config, data)`, after `build_data` on a fresh run, returns the `split` of the
    block through `init_from.split_block` (helpers `same_split`, `counted_split`, `seeded_rows_split`); the base class returns
    `unknown` with "this task does not rebuild a source's rows". It never refuses: an overlap is counted and marked (D-012, D-038).
  - **The summary and the bar.** `TaskTrainer._summary_head` takes a keyword `init_block`, `None` for a run without `init`, so
    its other callers are unchanged; with a block it writes `init`, `epoch_zero_of` and the three flags of `init_from.bias_of`
    after `init_scale_warning`, for a finished and a diverged run alike (D-040). Under `init` `run_sequence.epoch_zero` asks
    `TaskTrainer.loaded_baseline(config, model, data)` instead of calling the task's `initial_loss_check`; its default is `init_from.evaluate_loaded` (the call the sequence made before the hook, so no task
    but the one that overrides it moved) and `object_detection` is the task that overrides it, because `model.evaluate` cannot report `map50` (D-013, D-064 of plan d5e5ea4c). A task whose bar is absolute returns
    `Evaluation.loaded` from `evaluate_and_report` (`init_from.loaded_value`, the fit sidecar's `initial.metrics`; pretrain,
    language_model_pretraining and beit_tokenizer do not, their bar is a loss whose epoch-zero term is the loaded weights', plan 5c6cc105 D-012); `report`
    passes it to `bar_is_met(..., loaded=)`, which checks `init_from.beats_loaded` (D-039, D-050); no trainer attribute carries
    it. Tests: `tests/test_train/test_api/test_init_from_engine.py`, `test_init_from_families.py` and `test_init_from_runs.py`.
- **The mask-key rule** (D-004, D-005; why a pretrain run is reproducible and a resume does not leak). A mask is a function of a key
  and nothing stateful: `make_stateless_masked_patch_map_fn` (`dl_techniques/datasets/vision/masked_patches.py`) and
  `make_stateless_beit_mim_map_fn` (`beit_masking.py`) return `fn(index, image, *_)`. The SELECT and TEST masks are keyed on
  `(config.seed, split salt, row position)` and never on the stream seed; the TRAIN mask on `(stream seed, "train", counter)`;
  three salts, so no two streams see one mask at one index. A resume derives a NEW stream seed from `(seed, completed_steps)` (the
  first 4 bytes of `sha256`, `derive_stream_seed`), the split seed never changes, and no selection row can reach the train stream.
  Three things not to do, each measured or shown by a planted mutant: key the select or test mask on the stream seed (the same weights
  then score another `val_loss` after a kill, the reload check warns on every resumed run, the bar is not comparable across a
  kill); feed the stream seed to the split (`seed + step`, the legacy language idea, re-splits and leaks selection rows into train);
  share one mask generator between calls by swapping its `_rng` (a race under `AUTOTUNE`: 291 to 363 of 2,000 masks corrupted per pass
  at `sys.setswitchinterval(1e-6)` and none at the default interval, so a concurrency test of that guard must set the interval and
  restore it). BEiT therefore passes an `rng=` per call to `BeitMaskingGenerator.__call__` (`None` keeps the stateful path and the
  old draw) and builds `random.Random(f"{seed}:{salt}:{index}")` per row inside `tf.numpy_function`. The legacy stateful
  `make_masked_patch_map_fn` and `make_beit_mim_map_fn` stay, with their tests, though the two legacy trainers that called them, `train_mim` (BEiT) and `train_masked_completion` (energy transformer), were deleted by plan 0cf2bb0d (the api tasks use the stateless path); the trainers that read `load_image_streams` are now `beit_tokenizer`, `pretrain` and `dino` of `python -m train`.
- **The `time_series_forecasting` task** (plan 3a8319ef): `api/tasks/time_series_forecasting.py:TimeSeriesForecastingTrainer` supplies
  hooks and no stage, and is the second user of `fit_kwargs` and `resume_stream`. Seven families train it (`nbeats`, `prism`, `tirex`,
  `xlstm`, `ets`, `timestral`, `mdn`; `list_models task=time_series_forecasting` prints the variants); `deepar` and `adaptive_ema` are
  `forecast_models.UNSUPPORTED` rows, refused by name in `TimeSeriesForecastingConfig.problems` (`check_supported_family`), before any model
  code is imported and before the family registry is consulted, because they are not registered and the shared parse would only say
  "unknown family" (D-003, D-022: `deepar` is teacher-forced, so a served function would take the answer as input; `adaptive_ema` has no
  horizon). The groups (`TimeSeriesData`, `ForecastTransformArgs`, `ForecastMetricArgs`, `ForecastLossArgs`) are in `api/forecast_args.py`
  (not `api/args.py`, whose seven groups `_groups.py` pins); the adapters, the per-family tables (`ALLOWED`, `REFUSED`, `FORCED`,
  `SUPPLIED`, `FACTORIES`, held to the factories' signatures by `signature_census`; `FAMILIES` with a `FamilyRow` of `max_channels`,
  `static_batch`, `jit_refusal`, the measured `min_lookback` per variant, `min_lookback_over` and `min_horizon`) and the `RECIPES` are `api/forecast_models.py`; the data, the decode table and the report are
  `train/common/forecast_data.py` and `train/common/forecast_run.py`; `ForecastPredictor` and the export row are
  `api/forecast_predictor.py`. The last three import TensorFlow, so `train.api` imports them inside functions only.
  - **One decode row, one normalization.** `forecast_run.DECODE` has one row per family and head (`nbeats`, `prism_point`,
    `prism_quantile`, `tirex`, `xlstm_point`, `xlstm_quantile`, `ets`, `timestral`, `mdn`); the compiled metric, the post-hoc report,
    the Predictor and the export all read it (D-009), and the tests hold each row to the model's own forecast function. Do not decode
    in a fifth place. Normalization is ONE function, `forecast_data.context_stats_np` (a window centred on its context's FIRST value, then by the mean
    of the differences from it and the population standard deviation; a context with `std <= max(1.18e-38, scale_floor * mean|context|)` is flat
    and has scale 1.0, the default floor is 1e-6, D-005, D-040: the first-value anchor is what makes the float32 file equal `predict` at any
    level, so do not centre on a raw mean and do not floor the scale; the flat test itself is `forecast_series.flat_contexts` (through `served_flat` and `context_spread`), TF-free, which the csv check, `predict` (`flat`, a bool per window, a constant channel included) and the summary (`flat_windows`) read too, D-045, D-047: a flat window is trained and scored in the series' raw units; the tf and keras-ops twins write the same comparison with `FLOAT32_TINY` and a test holds them equal at the threshold, so do not write a second flatness rule; D-048, D-049: the decision is taken on the float32 value of the window by `flat_contexts`, `context_stats_np` and `standardize_tf` alike (the file is handed float32 windows; a denormal, a value below 1.18e-38, reads 0 in that value as TensorFlow's cast gives it, D-050, `served_values`), and the std is `span * std(deviation / span)` so that no raw deviation is squared: do not add an absolute guard above float32's smallest normal number and do not square a raw deviation in a float32 twin; only `resolution=True` reads the float64 data), with a tf twin
    (`standardize_tf`) and a keras-ops twin (`context_stats_ops`) a test holds equal; `nbeats`, `tirex` and `xlstm` have their own
    switch forced OFF in `FORCED` (D-023). Do not turn a model normalization on or add a second one.
  - **The stream rule.** The bank, the select and test windows are keyed on `(seed, split, index)` and never on the stream seed; the
    train windows on `(stream seed, counter)` inside the train segment; `resume_stream` returns `ForecastBatches.with_stream(completed_steps)`
    (`derive_stream_seed`, the pretrain function). Do not key a select window on the stream seed (the bar stops being comparable across
    a kill) and do not return `data` from `resume_stream` (a replay of epoch 0).
  - **The bar** (D-008, D-037, D-038): `success_value` is the lowest `val_mae` of the window, `success_threshold` is
    `min(naive-last, seasonal-naive, epoch-zero)` on the SAME fixed select windows (the epoch-zero term read from the fit sidecar in
    `evaluate_and_report`, never from a trainer attribute), `bar_is_met` is `forecast_run.beats_bar`: more than `forecast_run.tie_band(n_batches)` float32 steps
    below (`TIE_ULPS` imported from `segmentation_run`, widened by the square root of the select batch count above 16, D-043). There is no `success_threshold` field; do not add one. A tie or a float32 rounding step is a miss.
  - **Seams it uses.** `fit_kwargs` returns `steps_per_epoch` and `validation_steps` (the select cardinality over the batch);
    `compile_options` returns `{"jit_compile": config.jit_compile}` EXPLICITLY, `False` unless the field asks (D-014, D-028: Keras 3.8
    resolves `auto` to XLA whenever a GPU is present, so the two devices would build different graphs; `ets` refuses `true`; do not drop the
    key because `False` is the default). `config_problems(config, prefix, no_conformal_for=, because=)` has a keyword-only
    `because=None`: `None` yields the image sentence byte for byte (the two pinned tests do not change), forecasting passes its own
    (D-016). `check_model_loading` has a list or tuple branch beside its dict one (each output compared, D-007), and
    `finalize_last_epoch` and `report_data_free_run` take `predict_batch_size` (`None` is unchanged; a static-batch `timestral` predicts only
    at its batch). `ExportRule.served(model, record)` (default `None`, so the three image tasks export as before) is the one function both
    the `saved_model` endpoint and the tflite numeric check run, and the graph the tflite and onnx converters see
    (`ServedForecaster`, a registered layer, not a `Lambda`, which does not load under safe mode, D-011, D-026); `_input_spec` accepts a
    rank-2 `(lookback, channels)` shape only for a rule whose `shape_of` returns it. `check_export` raises the five measured refusals
    (`forecast_predictor.EXPORT_REFUSALS`) before anything is written; each has a test that builds the file anyway and fails when the
    reason stops being true. Do not drop a row to "try the cell", and do not add one without a measurement. The exported `.keras` file
    holds `ServedForecaster`, a class of the train package, which the wheel does not ship, so it loads only where the train package
    is importable (the source tree on the path, or an editable install); never write that the Keras loader alone loads it (a test scans
    every text for the claim, and loads the file in a fresh interpreter with and without `train`). `export` runs the task's `check` for
    the `keras` format of a served task too (D-042).
  - **Before the claim, and what stays after it.** `TimeSeriesForecastingTrainer.check_model_args` refuses, with no TensorFlow and no run directory: `precision`
    other than `float32` (D-041; `TimeSeriesForecastingConfig.problems`), a lookback or horizon below the family's measured minimum
    (`FamilyRow.min_lookback`, `min_horizon`: D-042), a selection or test count of fewer than one batch, more windows than a csv segment
    holds and a csv whose select segment is constant (`forecast_series.check_split_sizes`, the loader calls the same functions), an `ets/AAA` run without an int `model_args.seasonal_period` of at least 2 (`window_problems`, D-046), a csv of which more than 10 percent of the windows of a segment are resolution-flat (std above 0: the level hides the spread; an exactly constant stretch is genuine and never refused, D-047) and a csv column whose nonzero max |x| is outside the float32 range [1e-12, 1e15] (`forecast_series.check_csv_level`, D-045). Four
    refusals stay at the load, after the claim, because they need the generator or standardized windows, which load TensorFlow: an
    unknown `data.patterns` name, the default window count of `data.patterns` null against the batch (the generator names the
    patterns), a bank series that is non-finite (dropped at generation) and a zero baseline from a select set that is flat only in some
    windows. `load_model` holds the record to the model's BUILT window (`forecast_predictor.check_built_window`, the `MODEL_CHECKS`
    table) for every family, before the model is called.
  - **The TensorFlow-free half.** `api/forecast_series.py` (`read_csv_series`, `split_bounds`, `check_segments`, `refuse`) imports pandas
    and numpy only, and `api/forecast_args.py` imports nothing from `train.common`. The reason (D-036): `train.common`'s
    `__init__` imports `gpu`, which imports TensorFlow, so any import of `train.common.forecast_data` loads it, and the checks that need
    only the file (a missing column, a text cell, an unsorted time column, a segment too short) must run BEFORE `setup_gpu` and the claim
    of the run directory. `forecast_data` imports from it, so the sentence a user reads before the claim and the one the loader raises
    are one function; do not write a second csv reader or import `train.common`, `tensorflow` or `keras` in either module
    (`test_forecast_families.py` and `test_common_forecast_data.py` load them in a fresh interpreter).
  - **The record and the lister.** The fourth record kind: a `FORECASTING` row in every table of `TASK_TABLES`, in
    `PREDICT_WRITERS` and in `DATA_LISTERS` (a csv, `.npy` or `.npz` file; a directory refused by name; `predict` reads the record
    BEFORE it lists the data, D-012, so a forecasting run is never told "holds no image"). `task_record` reads the head, the levels and the
    median off the BUILT model through the decode row, so a resume, which asks for the record before `build_model`, has the model built
    for it there; do not recompute them from `model_args` (D-010). The user-facing description, with the measured gate numbers, is in
    [`README.md`](README.md). Tests: `tests/test_train/test_api/test_forecast_families.py`, `test_forecast_task.py`,
    `test_forecast_resume.py`, `test_forecast_predictor_and_export.py` and `tests/test_train/test_common_forecast_data.py`; they share
    `_forecast_fixtures.py` (the registry `world`, the one series csv writer, the numpy oracle of the standardization) and the
    pretrain resume test shares `_resume_protocol.py` (the SIGKILL chain and its assertions) with `test_forecast_resume.py`.
- **The `depth_estimation` task** (plan 9c7b9096): `api/tasks/depth_estimation.py:DepthEstimationTrainer` supplies hooks and no
  stage; it is the third user of `fit_kwargs` and `resume_stream` and the first of `optimizer_options`. One family, `depth_anything`
  (`vit_s`, `vit_b`, `vit_l`): the adapter `create_depth_anything`, the tables `ALLOWED`, `REFUSED`, `FORCED` and `SUPPLIED` (held
  to the factory's signature by `signature_census`), `RECIPE`, `depth_models.resolve_depth_args`, `check_weights` and `builtin_depth_models` are in
  `api/depth_models.py`; the groups (`DepthData`, `DepthTransformArgs`, `DepthMetricArgs`, and `DepthOptimArgs`, whose `auto` rate
  follows `model_args.pretrained`) and `depth_facts` are in `api/depth_args.py`; the data (`deal_megadepth_scenes`, `DepthStream`,
  `DepthBatches`, `load_depth_batches`) is in `train/common/depth_data.py` and the scoring (`loss_and_metrics`, `constant_baseline`,
  `layout_baseline`, `held_out_report`, `prediction_grid`) in `train/common/depth_run.py`; both import TensorFlow, so `train.api`
  imports them inside functions only. Rules a change must keep: the selection and test crops are keyed on `(seed, salt, pool
  index)`, never on the stream seed, and a resume moves only the stream seed (`DepthBatches.with_stream(completed_steps)`); the
  train stream is an infinite `PyDataset` whose batch `i` is a pure function of `(stream_seed, i)`, so `fit_kwargs` passes
  `steps_per_epoch` and `validation_steps`; a train draw tries up to `MAX_TRAIN_TRIES` (64) files from one generator, and a
  fixed-crop slot whose forward scan has run out takes the lowest unused qualifying pool file; the bar is `min(constant, layout, epoch-zero)` on the selection crops, the epoch-zero
  term read from the fit sidecar, met through `forecast_run.beats_bar`; the weights check and the optimizer refusal run in
  `DepthEstimationTrainer.check_model_args`, before the claim; `checkpoint_args.backup_every_steps` is refused in
  `DepthEstimationConfig.problems`, because a resume from a mid-epoch copy ends that epoch early and Keras 3.8 then raises at the
  next epoch of a `PyDataset` (lift it only when `test_keras_fails_the_epoch_after_a_cut_epoch_of_a_pydataset_*` fails, never by
  changing the shared `FinishKilledEpoch`); `compile_options` returns `jit_compile` false explicitly; `run_analysis` is the data-free
  analysis. The record is the fifth kind: a `DEPTH` row in every table of `TASK_TABLES`, in `PREDICT_WRITERS` and in `DATA_LISTERS`,
  and `export` refuses any traced shape but the record's (`depth_predictor.check_export`), because the converters write a file of
  the wrong size without an error; a `keras` file traces nothing, is the trained model and ignores `input_shape`. The user-facing description, with the measured numbers, is in [`README.md`](README.md). Tests:
  `tests/test_train/test_api/test_depth_task.py`, `test_depth_resume.py` (with the child `_depth_child.py`),
  `test_depth_predictor_and_export.py` and `tests/test_train/test_common_depth_data.py`.
- **The `language_model_pretraining` task** (plan 7806a290, Phase 4i first half; the D-NNN below are that plan's):
  `LanguageModelPretrainingTrainer` (`api/tasks/language_model_pretraining.py`) supplies hooks and no stage and is the fourth user of
  `fit_kwargs` and `resume_stream`. One family, `gpt2_lm` (`tiny` to `xl`). `api/text_models.py` holds the adapter `create_gpt2_lm` (a
  FUNCTIONAL model over the library GPT-2: float32 ids, an in-graph cast, the logits; never the bare `GPT2` and never `CausalLanguageModel`,
  whose `train_step` is custom, D-002), the tables `ALLOWED`, `REFUSED` and `SUPPLIED` (held to the factories' signatures by
  `signature_census`), `observe_gpt2`, `LM_RECIPE` and `builtin_text_models`; `api/text_args.py` the groups (`TextData`, the field-less
  `TextTransformArgs`, `LanguageMetricArgs`); `api/text_tokenizer.py` the tokenizer record, its digest and the pinned-directory check; and
  `api/text_predictor.py` the predictor and the export row. The record and the check use the standard library only, and the data
  (`train/common/text_data.py`: documents, split, stream, `TextBatches`) and the bars (`text_run.py`: the unigram, the strict compares) are
  imported by `train.api` inside functions only, because the package init of `train.common` loads TensorFlow (D-016). Rules a change must
  keep: the split never reads the stream seed and batch `i` is a function of `(seed, i)` through sha256 orders, not numpy's generator
  (D-003, D-017); `resume_stream` returns the same stream started at the settled step, never `data` and never a new seed (D-003); the
  unigram is counted, never evaluated (D-006), and the bar is strictly below beyond the tie band, never `<=` (D-020); `Evaluation.loaded`
  stays `None`, since a loss judged against the loaded weights would read backwards (D-012 of plan 5c6cc105); the tokenizer's files are
  hashed before the claim and before tiktoken's loader, which deletes a mismatching file (D-015), and `vocab_size` is the tokenizer's and
  no `model_args` key (D-004); `ExportRule.served` is a function, never `None`, or the tflite check never runs (D-032); `predict` scores by
  the training windows' rule (D-035). Tests, in `tests/test_train/test_api/`:
  `test_language_model_pretraining_{task,resume,families,predictor_and_export}.py` (the resume file with the child `_language_child.py`),
  `test_common_text_data.py` and `test_text_baselines.py`, sharing `_text_world.py`. The user-facing description is in
  [`README.md`](README.md), which holds the numbers of its GPU gate in its own block.
- **The `text_classification` task** (plan 7806a290, Phase 4i second half; the D-NNN below are that plan's): `TextClassificationTrainer`
  (`api/tasks/text_classification.py`) supplies hooks and no stage and overrides `fit_kwargs` and `resume_stream` as the language task's does. Two
  families train it, `bert` and `gpt2`: `api/text_models.py` holds `create_bert_classifier` and `create_gpt2_classifier` (FUNCTIONAL models of float32
  ids with the library's sentiment head, the padding mask read from the tokenizer's pad id inside the graph, D-055), their tables, `CLASSIFIER_RECIPE`
  and `builtin_classifier_models`; `ClassifierMetricArgs` (`api/text_args.py`) fixes the metric and its direction; `class_stream` and `class_split`
  (`train/common/text_data.py`) make the rows. Rules a change must keep: a row and its label move by ONE index array, never by two permutations
  (D-056), and a synthetic label depends on `(seed, split, index)`, not on the bank's size (D-075); the selection documents are the language task's
  for one seed and split (one `split_documents` rule), and what the two tasks share (`tokenizer_identity`, `documents_overlap`, `check_text_window`,
  `tokenized_corpus`, `text_run.report_run`) is shared, not copied (D-058); the bar is the majority share of the SELECTION split plus three binomial
  standard errors of it (`text_run.accuracy_margin`, D-076), strictly above in float32 with no band, never the bare share, `1 / num_classes`, twice
  chance, the train rows' share or `>=`, and `Evaluation.loaded` is set, so the bar must also beat the loaded weights, which the language task's loss
  bar does not (D-057); `gpt2` takes `gpt2_lm` as its one source, an untied `lm_head` dropped, and `bert` takes none (D-054); `fixed` is the
  vocabulary and the tokenizer's digest, never `seq_len` (D-040); the record is the eighth kind (`HEAD_KEYS` names `class_names`, D-062) and its
  predictor shares `_TextPredictor` with the language model's (D-064); the export rule has a served function and a sample and refuses no cell (D-063).
  Tests, in `tests/test_train/test_api/`: `test_text_classification_{task,resume,families,predictor_and_export}.py` and `test_text_init_pairs.py`,
  sharing `_text_world.py`. The user-facing description is in [`README.md`](README.md), whose gate block covers both text tasks.
- **The `beit_tokenizer` task** (plan fa94f59c, Phase 4j; the D-NNN below are that plan's): `BeitTokenizerTrainer` (`api/tasks/beit_tokenizer.py`) supplies hooks and no stage and
  overrides `fit_kwargs` and `resume_stream`. One family, `vq_vae_rotation` (one variant, `small`): `api/tokenizer_models.py` holds the adapter `create_vq_tokenizer` (the library
  CLASS built with the encoder's stride set to the patch, the code grid proved by running it), the flat tables `ALLOWED`, `REFUSED` and `SUPPLIED` (held to the constructor's
  signature by `signature_census`), `RECIPE` (held equal to the legacy `TrainingConfig`), `observe_tokenizer` and `builtin_tokenizer_models`; `api/tokenizer_args.py` the groups
  (`TokenizerData`, `TokenizerMetricArgs`) and the geometry check; `common/tokenizer_data.py` the batches, the constant-image baseline and `TokenizerCodes`. Rules a change must
  keep: the task adds no `train_step`, no loss and no metric, because the file it saves is the `VQVAERotationTrick` that `beit_mim` loads (D-003, D-037:
  `test_the_task_compiles_no_loss_and_no_metric`, `test_the_task_adds_no_train_step_no_figure_and_no_callback`); `bar_is_met` reads both parts of the bar, each through the repo's
  one definition (`forecast_run.beats_bar`, `pretrain_run.usage_meets_floor`), never a bare compare, and the codebook part is TWO floors: the pooled one is met by a code that is the
  cell index alone wherever the grid has 64 cells, so `tokenizer_data.per_cell_meets_floor` judges what one cell carries, and neither floor tests locality (one image-wide id repeated at every cell
  meets both, so the reconstruction part is the only evidence of local content) (D-067: `test_a_tokenizer_whose_code_is_the_cell_index_alone_misses_though_its_pooled_perplexity_meets_the_floor`;
  D-072: `test_an_image_wide_code_repeated_at_every_cell_meets_both_floors_so_the_floors_do_not_test_locality`; D-038: `test_the_bar_needs_both_parts`,
  `test_eight_compiled_constant_models_are_not_called_a_success_though_a_bare_compare_would_call_some`); the geometry rule checked before the claim is held equal to a real build of the
  library class at every patch and side (D-065: `test_the_pre_claim_geometry_rule_is_exactly_what_the_library_can_build`) and every offered model key to the type its constructor declares, a bool being no int and no
  float and `use_ema` `true` or `false` only, because the library reads the string "False" as true (D-071: `test_a_value_the_library_reads_as_another_is_refused_before_the_claim`); the usage is counted once, after `fit`, on the BEST weights and before
  `report_data_free_run` swaps the last epoch's in (D-039: `test_a_best_epoch_that_is_not_the_last_reports_the_best_weights_usage_and_not_the_last_ones`); `resume_stream` is
  the batches object's `with_stream(completed_steps)` and `resume_stream_exact` stays false (D-040: `test_resume_stream_returns_a_stream_that_is_not_the_fresh_one_and_keeps_what_the_sequence_checks`); the row's `fixed` holds the codebook size and the image size, the second by POLICY, since every
  weight copies across sizes (D-050: `test_production_order_the_image_size_is_refused_before_the_claim_by_policy_though_every_weight_would_copy`), and its refusal is the row's own `policy` sentence, never the engine's "sizes its weights by"
  (D-066: `test_a_key_held_by_policy_is_a_fixed_key_with_a_reason`); `served` is the registered
  layer `TokenizerCodes`, because a functional model over `encode_to_indices` builds and fails when it runs (D-045: `test_the_served_layer_returns_int32_grids_and_names_its_model_in_its_config`). `beit_mim` holds a tokenizer run's own `task.json` to its patch,
  size and statistics before the claim, reading it beside the file's resolved path (D-052, D-068: `test_beit_mim_reads_a_tokenizer_run.py`). Tests, in `tests/test_train/test_api/`:
  `test_beit_tokenizer_{task,resume,families,predictor_and_export,init}.py` and `test_common_tokenizer_data.py`, sharing `_tokenizer_world.py`. The user-facing description is in
  [`README.md`](README.md), which holds the numbers of its GPU gate in its own block.
- **The `dino` task** (plan e3381378, Phase 4k; the D-NNN below are that plan's): `DinoTrainer` (`api/tasks/dino.py`) supplies hooks and no stage and overrides `fit_kwargs`, `validation_stream`,
  `resume_stream` and `_callbacks`. One family, `dino_v1` (`tiny` and `small`): `api/dino_models.py` holds the adapter `create_dino_model` (the library `DINOTrainingModel`, built with its rank-5 input
  and its views and grid PROVED by two forward passes), the flat tables `ALLOWED`, `REFUSED` and `SUPPLIED` (held to the three constructors' signatures by `signature_census`), `RECIPE`, `observe_dino` and
  `builtin_dino_models`; `api/dino_args.py` the groups (`DinoData`, `DinoTransformArgs`, `DinoMetricArgs`) and the geometry rule; `api/dino_predictor.py` the predictor and the export row;
  `common/dino_data.py` the batches (the multi-crop train stream and the cached probe streams) and `common/dino_run.py` the callbacks (`CompiledTeacherEMA`, `CentreFile`) and the probe wiring. Rules a change must
  keep: the task adds no `train_step`, and a run passes no `validation_data` and calls no `evaluate` (`DINOLoss` moves its centre inside `call`; the one shared hook is
  `TaskTrainer.validation_stream`, whose default returns the very `select_ds`) (D-003, D-007, D-022: `test_the_task_adds_no_train_step_and_no_stage`,
  `test_the_task_validates_on_nothing_and_a_run_has_no_validation_steps`, `test_the_default_returns_the_very_selection_stream_object`,
  `test_the_centre_advances_exactly_steps_per_epoch_times_per_epoch_and_no_evaluate_touches_the_dino_model`, `test_a_dino_shaped_fit_advances_the_centre_exactly_once_per_training_step`);
  epoch zero runs the frozen networks and a THROWAWAY loss, never the run's (D-022: `test_epoch_zero_leaves_the_centre_the_weights_the_step_and_the_random_state_alone`); the bar is two
  parts read through the one pure function `judge`, each strict, with a margin that is a function of two measured spreads and never a typed number, one row per dataset and variant read only through `margin_row`, and a combination with no row refused before the claim (D-004, D-026, D-055; D-023, D-024 of plan e37ac803:
  `test_the_margin_table_has_the_three_measured_rows_and_each_is_the_function_of_its_two_spreads`, `test_a_variant_reads_its_own_margin_row_and_never_the_tiny_one`,
  `test_a_variant_with_no_measured_margin_row_is_refused_before_the_claim_with_the_reason`, `test_a_run_that_meets_one_part_misses_and_the_text_names_the_other`,
  `test_the_bar_needs_both_parts_over_the_real_numbers`, and a baseline or epoch-zero term that is not a number is a miss, never a dropped term (D-096:
  `test_the_verdict_has_no_threshold_for_a_term_that_is_not_a_number_and_misses_part_one_saying_which`)); the probe's bank is the first fit rows in the split's seeded order and a function of `seed` alone, never a shuffle
  (D-095: `test_the_bank_is_a_function_of_the_seed_alone_the_first_fit_rows_in_their_seeded_order_whatever_the_global_seed`); the task's four callback values (the EMA warmup in steps, the cosine
  horizon, the teacher temperature from `teacher_temp` to `teacher_temp_final`, the `k20` column of the bar's terms) are held to the legacy trainer's functions (D-097: `test_dino_task_wiring.py`), a
  `model_args.ema_warmup_epochs` not below the run's epochs is refused before the claim, and one that rounds to every step of the run after the data loads and before the model is built (D-100, D-109: `test_a_warmup_that_rounds_to_every_step_of_the_run_is_refused_though_its_epochs_are_below_the_run`), a `debug_args.smoke` run exempt from both (it is one epoch with no bar, so the recipe's warmup of one epoch leaves its teacher frozen), a NaN student ends the run through its loss alone (D-102), and a resume that only reports restores the centre first (D-103);
  the probe sits before the stopper and the CSV logger and writes every key every epoch (D-008:
  `test_the_csv_has_every_probe_key_each_epoch_and_no_val_column_and_the_probe_sits_before_the_csv_logger`); the teacher's EMA is compiled with its decay a TENSOR argument and its step read from
  `optimizer.iterations` (D-009, D-024: `test_the_compiled_update_equals_the_legacy_eager_update_bit_for_bit_after_every_update`); the centre is written atomically at each epoch end, and
  `backup_every_steps` is refused (D-010, D-050: `test_a_resume_restores_the_centre_exactly_and_a_fresh_run_reads_no_file`,
  `test_resume_stream_returns_a_stream_that_is_not_the_fresh_one_and_keeps_what_the_sequence_checks`); the constants offered as keys are only those the measurement record names a value for
  (D-002, D-044: `test_the_census_classifies_every_parameter_of_the_constructors_in_both_directions`); a SavedModel carries the training model's weights and the `.keras` export needs no
  `train` package (D-063, D-066: `test_the_limit_the_export_note_states_is_still_real_a_savedmodel_carries_the_training_models_weights`,
  `test_an_exported_keras_file_holds_library_layers_only_and_loads_where_the_train_package_cannot_be_imported`); a dino run seeds a `vit` by its student and is no `init` target (D-013, D-068, D-069:
  `test_the_unit_plan_of_a_dino_student_into_a_vit_pairs_every_backbone_weight_and_leaves_nothing_over`, `test_init_naming_any_run_is_refused_before_the_claim_with_the_reason`). The recipe
  notices state the recipe, name both README blocks and say that a combination they do not list was not trained by a gate, never a figure of a gate (D-015, D-049; D-025 of plan e37ac803). Tests, in `tests/test_train/test_api/`: `test_dino_{task,task_wiring,resume,families,predictor_and_export,init}.py`,
  `test_common_dino_data.py`, `test_dino_run_callbacks.py` and `test_the_validation_stream_seam.py`, sharing `_dino_world.py`. The user-facing description is in [`README.md`](README.md); its GPU gate has run, and the README holds the numbers of its GPU gate in its own block
  ("Measured: the dino gate"). Phase 4l (plan e37ac803: code done, its GPU gate has run) adds a second block, "Measured: the dino gate of Phase 4l",
  and leaves the first as the 4k night wrote it (`test_the_first_dino_block_is_the_4k_nights_record_byte_for_byte`).
- **The `object_detection` task** (plan d5e5ea4c, Phase 4m: code done, its GPU gate has run; the D-NNN below are that plan's): `ObjectDetectionTrainer` (`api/tasks/object_detection.py`) supplies the ten required hooks and no stage,
  and overrides `fit_kwargs`, `resume_stream`, `compile_options`, `_callbacks`, `initial_loss_check`, `loaded_baseline`, `init_identity` and `init_overlap`. One family, `yolo12` (`n` and `s`): `api/detection_models.py` holds the adapter
  `create_yolo12_detector` (the library `YOLOv12MultiTask` with its detection head only, its anchors and width PROVED against the built graph, D-049), the flat tables `ALLOWED` (empty), `REFUSED` and `SUPPLIED`, `RECIPE`,
  `MARGIN_ROWS`, `observe_yolo12` and `builtin_detection_models`; `api/detection_args.py` the groups, the multiple-of-32 rule and the pre-claim `detection_facts`; `api/detection_predictor.py` the predictor, the export row and the
  refusal of `onnx`; `common/detection_data.py` the reader, the one stretch, the cache and the streams; `common/detection_run.py` the instrument `map_of`, the calibrated clone, the callback, the loss factory and `ServedDecode`.
  The record is the eleventh kind (`predictor.build_detection_record`): a row in each table of `TASK_TABLES` and in the command line's lister and writer, with the output check held to the record's anchors, width and classes
  (`test_every_table_of_the_record_reader_has_a_row_for_the_task`, `test_the_output_of_a_zero_image_is_held_to_the_records_anchors_width_and_classes`).
  Rules a change must keep: the task adds no `train_step` and calls no `evaluate` or `predict` on the instrument path, and no module of `api/` imports TensorFlow or Keras at module scope
  (D-024, D-053: `test_the_task_and_the_run_module_hold_no_train_step_and_no_evaluate_or_predict_call`, `test_the_module_imports_no_tensorflow_and_no_keras`); `jit_compile` is off, explicitly
  (D-045: `test_the_compile_options_set_jit_compile_off_explicitly`); the monitor is `val_map50` with its direction pinned to `max`, because the library resolves it to `min` and would keep the WORST epoch, and the callback sits before the
  stopper, the checkpoint and the CSV logger (D-005: `test_the_library_reads_val_map50_as_a_metric_to_minimise_so_the_direction_is_pinned_in_the_config`,
  `test_the_callback_sits_before_the_stopper_the_checkpoint_and_the_csv_logger_and_both_stoppers_read_the_key_to_maximise`); the bar is two parts read through the one pure function `judge`, each strict, with a margin
  that is a function of two measured spreads and a floor that is a function of the null's class counts, one row per variant read only through `margin_row`, and a variant with no row or an `epochs` above the longest run the null was
  measured for refused before the claim (D-004, D-016, D-048: `test_part_one_is_strictly_above_the_larger_of_prior_and_epoch_zero_plus_the_margin`, `test_part_two_is_the_class_floor_at_the_best_epoch`,
  `test_a_run_that_meets_one_part_misses_and_a_run_that_meets_neither_names_both`, `test_a_bar_term_that_is_not_a_number_has_no_threshold_and_is_named`,
  `test_each_rows_numbers_equal_their_arithmetic_and_the_floor_is_reachable`, `test_a_variant_with_no_bar_row_and_too_many_epochs_are_refused_by_the_hook_before_the_claim`); the instrument scores a model that emits nothing as 0.0 and a
  failure as NaN with its cause, never 0.0 (D-006: `test_a_model_that_emits_nothing_scores_exactly_zero_and_not_nan`, `test_a_non_finite_output_scores_nan_and_the_cause_is_logged`,
  `test_a_scoring_exception_scores_nan_and_the_cause_is_logged_never_zero`), runs the model through a graph-compiled forward (D-035: `test_the_forward_of_the_real_model_is_graph_compiled_and_map_of_uses_it`), and is held
  by controls that can fail (`test_a_faithful_detector_scores_high_and_the_mean_of_the_per_class_ap50_is_the_ap50`); epoch zero is a BatchNorm-calibrated CLONE and the live model, its weights and its seed generators stay
  bitwise untouched (D-007, D-027: `test_a_calibrated_clone_has_the_weights_of_the_model_and_its_own_batchnorm_statistics_and_the_model_is_untouched`, `test_epoch_zero_reads_the_clone_and_leaves_the_live_model_alone`); the loss is
  built for the model's size, class count and `reg_max` and refused otherwise (D-015: `test_the_loss_is_built_for_the_models_size_classes_and_reg_max`), and the assigner and the decode are the library's legacy ones, unchanged
  (D-033, D-034); the labels, the ground truth and the `max_boxes` cut come from ONE reader, the stretch and its inverse are one function each, the stream is stateless and never a `from_tensor_slices` of the cache, and a
  cache is refused inside a git tree (D-002, D-043, D-044: `test_a_label_row_set_equals_what_the_loader_builds_for_every_fixture_image`, `test_the_scorers_builder_and_the_inverse_agree_on_every_box`,
  `test_no_random_op_of_the_stateful_family_is_used`, `test_both_streams_are_unaffected_by_the_stream_seed_and_by_a_resume`, `test_the_cache_is_never_copied_into_memory_through_from_tensor_slices`,
  `test_a_cache_directory_inside_a_git_tree_is_refused_to_build_and_to_read`); a resume restores the weights and the optimizer from a mid-epoch copy (D-046, D-056:
  `test_the_kill_lands_between_two_batches_of_epoch_one_and_the_resume_starts_there`); `best_model.keras` loads where `train` is not importable, and the exported `.keras` file names `ServedDecode`, so it does not (D-060:
  `test_best_model_keras_loads_in_a_process_that_never_imports_train_and_gives_the_models_output`); `predict` runs ONE image at a time so its answer does not depend on the folder (D-061:
  `test_the_same_bytes_give_the_same_bits_on_every_call_whatever_stands_beside_the_image`), and writes its index last (`test_a_writer_that_fails_half_way_leaves_its_arrays_and_no_index`); `export` offers `keras` and `saved_model`
  and, when the export's own check against the served function passes, `tflite`, at the trained size only, and refuses `onnx` by name with a control that fails the day onnxruntime loads the file (D-062: `test_the_served_layer_equals_the_numpy_decode_within_the_p5_bound_with_boxes_normalized_and_scores_in_the_unit_interval`,
  `test_onnx_is_refused_by_name_with_its_cause_before_a_file_is_written`, `test_the_refusal_of_onnx_still_has_its_reason_the_file_the_exporter_writes_is_refused_by_onnxruntime`,
  `test_another_size_is_refused_in_every_format_before_a_file_is_written`); the head of a detector is its three class branches and means the record's `class_names`, no pair of another task is declared in either direction, and a
  variant change fails after the claim by the weight check (D-014, D-065, D-066: `test_the_head_is_the_three_class_branches`, `test_a_class_change_resets_exactly_the_declared_branches_and_copies_the_rest`,
  `test_preclaim_no_row_declares_a_detection_source_and_the_detection_row_declares_no_source`, `test_transfer_another_variant_is_refused_with_nothing_assigned`); under `init` the epoch zero is the LOADED weights' reading through the
  hook `TaskTrainer.loaded_baseline`, nothing calibrated (D-013, D-064: `test_loaded_the_reading_is_the_models_as_it_is_with_no_calibration_and_the_live_weights_untouched`,
  `test_the_default_is_the_old_call_with_the_models_data_and_the_tasks_hint`, `test_no_shipped_task_overrides_the_hook_but_the_ones_named`). The recipe notice states the recipe and where the gate's numbers are and quotes no
  figure of a gate (D-050: `test_the_recipe_notice_states_the_recipe_and_points_at_the_block_and_quotes_no_figure_of_any_gate`). Tests, in `tests/test_train/test_api/`:
  `test_{common_detection_data,detection_families,detection_run,detection_task,detection_task_wiring,detection_resume,detection_predictor_and_export,detection_init}.py` and `test_the_loaded_baseline_seam.py`, sharing
  `_detection_world.py`. The user-facing description is in [`README.md`](README.md), which holds the block "Measured: the detection gate" for the numbers of its GPU gate.
- **Per-task tables, not `if task ==` branches** (D-006). `train.api.predictor` holds one table per concern, each keyed by the task
  word: `RECORD_KEYS`, `DATA_KEYS`, `GEOMETRY_CHECKS`, `TAIL_CHECKS`, `INPUT_SHAPE_OF`, `INPUT_KEY`, `MODEL_CHECKS`, `OUTPUT_CHECKS`,
  `PREDICTORS` and `EXPORT_RULES` (an `ExportRule(shape_of, check, note, served, sample)`: the shape `export` traces, the cells it refuses, the
  sentence it logs, `served`, the function a file runs (see the forecasting bullet), and `sample`, the batch the tflite check feeds), collected in `TASK_TABLES`;
  `train.api.cli.PREDICT_WRITERS` is the table of what `predict` writes and `train.api.cli.DATA_LISTERS` the table of what `data=`
  may name. `record_problems` refuses a task missing from a table of `TASK_TABLES` (the rule is in Adapter rules above), naming the tasks
  of the first table it is missing from, and the identity (`class_names`) and statistics (`normalize`, `mean`, `std`) checks run
  only for a task whose `RECORD_KEYS` hold those keys. A record kind is a row in each of the 10 tables of `TASK_TABLES` plus one in each of the
  2 cli tables, `PREDICT_WRITERS` and `DATA_LISTERS`;
  `test_a_third_task_record_dispatches_by_table.py` walks `TASK_TABLES` with a fake task. All eleven tasks write a record, `pretrain`
  the sixth (plan 5c6cc105 D-009; its predictor, served function and export check are `api/pretrain_predictor.py`, D-013),
  `language_model_pretraining` the seventh (plan 7806a290: `api/text_predictor.py`), `text_classification` the eighth (the same
  module, whose two predictors share a base class and the language model's export functions) and `beit_tokenizer` the ninth (plan fa94f59c
  D-044 to D-047: `api/tokenizer_predictor.py`, whose served function is the registered layer `TokenizerCodes` of `common/tokenizer_data.py`,
  D-045; its `MODEL_CHECKS` row proves the code grid by running the model, and its family has an `observe`) and `dino` the tenth (plan e3381378:
  `api/dino_predictor.py`, whose served function is the derived feature model of the student; its `INPUT_SHAPE_OF` row is the rank-5 view set the
  training model takes, its `MODEL_CHECKS` row holds the views, size, patch and widths to the record before the model is called): do
  not write a partial record for a new task, a record that exists makes `load_model` dispatch on the task's rows. Do not add an `elif task ==` to
  `load_model`, `input_shape_of`, `_run_on_zeros` or the predict command. The help text of `cli.PREDICT_OPTIONS` and
  `cli.EXPORT_NOTES` names every task's output; `test_export_per_family.py` pins phrases of it.
- **The help path stays under 1 s** (its import rule and the refusal before the claim are in Adapter rules above): heavy
  imports go inside functions, and a refusal that needs no data also comes before `setup_gpu` (`TaskTrainer.run`'s docstring lists them).
- **A group's file and its dotted keys are layers, in ONE place** (D-021 of plan 98b866fb): `cli.layer_command_line` merges
  the `config=` file, a path-form group's file (`data=<file>`, or `data: <file>` in the config file) and the dotted keys
  (`data.max_samples=100`, which win), and reads dotted keys that state no `format` as the file's (a `data.format=` that differs from the file's is refused naming both, D-025: the file's keys would stay in the group). `parse_task_arguments` is
  the one parser of a task's command line (`run_task` and the README guard both call it). Do NOT read a data file in
  `parse_dotlist`, coerce the dotted keys before the file is read, or let a dotted key replace the file's mapping.
- **Exit codes**: a run with `success` false is 1, anything else is a traceback (exit 2 for a `DLTrainError`: Adapter rules
  above). Do not widen the one `except DLTrainError` in `main`.
- **An export is not `model.export`**: `api/exporting.py` traces with `training=False`
  (a drop-path model is otherwise random in `serve`). `train.api.export` is the function, so the
  module is not named `export`.
- **Figures, analysis and TensorBoard knobs** (the user-facing table, what each writes and the measured costs are in
  [`README.md`](README.md); this is the contributor's side). The region between the markers is read by
  `tests/test_train/test_api/test_the_knob_docs_name_real_keys.py`, which checks every `<group>_args.<field>` and
  `data.<field>` key in the document (and any `=value`), the defaults in a `Default` column, the `Read at` paths and
  `Class.attr` names, the output file names, the `summary.analyzer.*` keys and the `TaskTrainer.*` names and signatures
  against the code, forbids a duration outside the README's cost table (which is recomputed from
  `test_api/knob_cost_evidence.json`), and fails when a knob is not named. The wording of a description is unchecked.
  Add a knob to `AnalysisArgs` or `LoggerArgs` and this region and the README's change in the same commit.

<!-- knobs:begin -->
| Key | Default | Read at |
|---|---|---|
| `analysis_args.figures` | `true` | `train.api.fit_callbacks.build_callbacks` (dashboard and `figure_callbacks`; `TaskTrainer._callbacks` calls it), `train.api.run_sequence.train_or_restore` (creates `visualizations/`), the task's `evaluate_and_report` |
| `analysis_args.model_analysis` | `true` | the task's `evaluate_and_report`, which calls `TaskTrainer.run_analysis` through `classification_run.report_best_weights` |
| `analysis_args.epoch_analysis_every` | `0` | `train.api.fit_callbacks.build_callbacks`: `create_callbacks(include_analyzer=N > 0, analyzer_epoch_frequency=max(N, 1), analyzer_start_epoch=max(N, 1))`; a resume passes `analyzer_on_train_begin=False, analyzer_first_epoch=False` |
| `analysis_args.conformal_alpha` | `null` | the task's `evaluate_and_report`, `train.common.conformal.run_conformal` |
| `analysis_args.eval_batch_size` | `"auto"` | `AnalysisArgs.resolve_auto` (the recipe's `analysis_args` entry, else `EVAL_BATCH_SIZE`); the task's `build_data` (in-memory splits), `evaluate_and_report` (`report_best_weights` figures, `finalize_last_epoch` load check) and `TaskTrainer.run_analysis` (`predict_batch_cap`) |
| `logger_args.tensorboard` | `{}` | `train.api.fit_callbacks.build_callbacks` (`include_tensorboard=... is not None`); `LoggerArgs.problems` refuses a non-empty dict |

The hooks a task author touches for these outputs (all on `TaskTrainer`, documented at their definitions
and in the module docstring of `api/trainer.py`):

- `TaskTrainer.figure_callbacks(config, data, vis_dir)` is optional (default none). It is called only while
  `analysis_args.figures` is true, with `visualizations/` already created, and its callbacks go after the
  epoch log line and before the dashboard, so they must not edit `logs`. The generic dashboard is not part of
  it: the base class draws it from whichever of `loss`, `accuracy`, `top_5_accuracy`, `miou` and `lr` the logs
  hold (D-022). End-of-run figures belong to `TaskTrainer.evaluate_and_report(config, data, fit)`, which is
  required and reads the same switch.
- `TaskTrainer.run_analysis(config, model, test_data, history, experiment_name, run_dir)` is optional. Its
  default picks the analyzer configuration by the model's output rank (a rank-2 classifier gets the stock call,
  unchanged) and returns what `run_model_analysis` returns, `None` when the analysis raised. A task that wants
  `failed_analyses` calls it through `report_best_weights(run_analysis=..., name_failed_analyses=True)`, as the
  classification task does; the legacy trainers do not, so their summaries keep their keys.

`failed_analyses` (`run_summary.failed_analyses`) is the only place a swallowed analyzer failure becomes visible in the
summary. It maps each name to its reason, and names every analysis the analyzer attempted that left no result: an
analysis (`weights`, `calibration`, `information_flow`, `training_dynamics`, `spectral`), a figure set that raised
(`visualizer:<analysis>`, `visualizer:summary`), `analysis` (a failure before any analyzer ran) and `model_analysis`
(the seam returned `None`). The analyzers record the exception text where they swallow it
(`AnalysisResults.record_failure`), and `ModelAnalyzer.analyze` runs each analyzer and each figure in isolation, writes
`analysis_results.json` before the first figure and re-raises the first exception at the end (D-027). When any name is
present, `summary.analyzer.status` reads `partial` instead of `success` (`report_best_weights` does it); the other
statuses are unchanged. The key is absent when nothing failed. Do not derive the mapping from the status and do not
remove the isolation: it is deliberate, the silence was the defect (D-020, anchor at `run_summary.py:failed_analyses`).
The default `run_analysis` passes the run's `seed` as the analyzer's `random_state` (D-027), so the bootstrap
`pl_pvalue` is reproducible between runs of one seed; the legacy trainers stay unseeded.
<!-- knobs:end -->

- **Parity with the legacy trainer is measured for `vit_pico` on CIFAR-10, for `cliffordnet/nano` on Imagenette
  at batch 32 and 128 px, and, against the legacy trainers as corrected by plan 98b866fb (step 10, 20 epochs, protocol sha256
  `17593391dee83f658788dfbca84e1eb7d0c2b208a421a0fb325a13bb00d96ffc`), for `convnext_v1`, `convnext_v2`, `cliffordnet/nano` and
  `cliffordnet_hier/hier_345` on CIFAR-10 and for `convunext/tiny` on Oxford-IIIT Pet: all five PASS (table in
  `src/train/README.md`). It is not measured for the shipped `cliffordnet` recipe (batch 8 at 224 px, lr 1e-3 unscaled).** Do not
  claim it for another family or recipe without a run. A parity number made before the fixes of that plan (the layer scale, the
  GRN, the AutoAugment table) is a number of the old legacy trainer.
- **Parity for `image_denoising` is a MISS, not a pass** (plan d483ffab step 15, rule D-007 with the user's ruling D-036):
  `bfconvunext/tiny` against `train.bfunet.train_convunext_denoiser`, 30 epochs, 3 API seeds against 3 legacy seeds, passes 4 of 7
  gated scalars and misses the last `val_psnr`, `kodak24` at `sigma_255` 15 and `cbsd68` at 15 (the API arm is above legacy on all
  seven). Six of the seven T exceed 0.5 dB, so the four passes have little power. The table, the known pipeline differences and
  the supplementary patch-mode result are in `src/train/README.md`; do not cite this task as parity-checked.
- Tests: `tests/test_train/test_api/`. Scope pytest to that directory; the whole of it takes a long
  time (the export-per-family file alone is minutes).
