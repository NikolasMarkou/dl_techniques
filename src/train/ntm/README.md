# `train.ntm` — Neural Turing Machine trainers + MANN benchmark surface

This package holds the training entry points for the NTM models in
`dl_techniques.models.neural_computer.ntm`, plus a benchmark/metrics surface for
memory-augmented neural networks (MANNs) modelled on the NTM/DNC literature.

**Import path.** Everything here lives under `train.ntm`:

```python
from train.ntm import CopyTaskGenerator, CopyTaskConfig, evaluate_copy_task
```

If a snippet you found elsewhere imports these names from a standalone
benchmarks package, it is stale: no such package exists here, and this one is
not installable under any other name.

## Contents at a glance

| Module | What it is | Called by an entry point? |
|--------|------------|---------------------------|
| `train_ntm.py` | Single-task copy-task trainer (runnable) | — it *is* an entry point |
| `train_multitask.py` | Six-task multi-task trainer (runnable) | — it *is* an entry point |
| `run_benchmark_suite.py` | Benchmark-suite CLI over a saved `.keras` model (runnable) | — it *is* an entry point |
| `config.py` | Task/benchmark config dataclasses | yes |
| `data_generators.py` | Copy, associative recall, repeat copy, priority access, traversal, dynamic n-gram, algorithmic | yes |
| `metrics.py` | `evaluate_*` functions + stateful `keras.metrics.Metric` classes | evaluate functions: yes, via `harness.py`; classes: **no** |
| `harness.py` | `BenchmarkHarness`, `create_benchmark_callbacks` | `BenchmarkHarness`: yes, by `run_benchmark_suite.py`; `create_benchmark_callbacks`: **no** |
| `compositional_generators.py` | SCAN / COGS / CFQ generators | `ScanGenerator`: yes, via the `scan` benchmark; COGS/CFQ: **no** |
| `babi_generator.py` | bAbI QA story generator | yes, via the `babi` benchmark |
| `ntm_figures.py` | Copy and multi-task figure suite: addressing, memory usage, accuracy curves | yes, by both trainers |

The authoritative list of public names is `__all__` in `src/train/ntm/__init__.py`.

---

## Runnable entry points

There are **three**: `train_ntm.py`, `train_multitask.py` and
`run_benchmark_suite.py`. All three parse arguments before touching a GPU, so
`--help` prints and exits 0 without starting a run — pinned by
`tests/test_train/test_ntm/test_ntm_trainers.py::TestCommandLineContract`, which
tripwires `setup_gpu`.

All three build a **local** `argparse.ArgumentParser` (the Pattern 2 shape
documented in `src/train/AGENTS.md`) rather than extending
`train.common.create_base_argument_parser`, whose vision-oriented flags none of
them reads.

### 1. Copy task — `train_ntm.py`

Builds `create_ntm(...)` (from `dl_techniques.layers.memory`) inside a functional
Keras model with a sigmoid output, holds out `--validation-split` of the
`CopyTaskGenerator` data as a deterministic evaluation split, trains on the rest
with the task mask supplied as `sample_weight`, saves
`<results_dir>/final_model.keras`, then calls `evaluate_model` on the held-out
sequences.

```bash
MPLBACKEND=Agg python -m train.ntm.train_ntm --help

MPLBACKEND=Agg python -m train.ntm.train_ntm \
    --epochs 50 --batch-size 32 --learning-rate 1e-4 \
    --sequence-length 20 --vector-size 8 --num-samples 100000 \
    --memory-size 128 --memory-dim 20 --controller-dim 100 \
    --gpu 1
```

Flags (verbatim from `--help`):

| Flag | Default | Notes |
|------|---------|-------|
| `--epochs` | `100` | maximum training epochs |
| `--batch-size` | `64` | rows per batch |
| `--learning-rate` | `0.001` | Adam learning rate |
| `--patience` | `50` | EarlyStopping patience |
| `--gpu` | `None` | GPU device index |
| `--memory-size` | `128` | memory locations |
| `--memory-dim` | `20` | width of one memory slot |
| `--controller-dim` | `100` | controller hidden size |
| `--controller-type` | `lstm` | `lstm`, `gru` or `feedforward` (the three `NTMConfig` accepts) |
| `--num-read-heads` / `--num-write-heads` | `1` / `1` | |
| `--sequence-length` | `20` | copied payload length (total timeline is `2*L + delay + 2`) |
| `--vector-size` | `8` | bits per timestep; the input carries `vector_size + 2` channels (start + delimiter) |
| `--num-samples` | `100000` | generated up front, in memory |
| `--clip-norm` | `1.0` | optimizer `clipnorm` |
| `--validation-split` | `0.1` | fraction of the generated rows held out for evaluation |
| `--num-eval-samples` | `20` | sequences drawn from the held-out split for the post-training report |
| `--success-threshold` | `0.9` | sequence accuracy above which the log says SUCCESS |
| `--viz-frequency` | `5` | per-epoch figure cadence; epoch 1 is always drawn |
| `--num-viz-samples` | `64` | rows per length in the length-generalization figure |
| `--no-figures` | off | skip every figure, per-epoch and end-of-run |
| `--no-epoch-analyzer` | off | skip the per-epoch WeightWatcher/ModelAnalyzer pass |

Both NTM trainers use **local** parsers, so this table is the whole surface:
there is no inherited vision-oriented tail (`--dataset`, `--image-size`,
`--weight-decay`, `--lr-schedule`, `--show-plots`), and passing one is an error
rather than a silent no-op.

### 2. Multi-task — `train_multitask.py`

One NTM trained on six tasks simultaneously (`copy`, `associative_recall`,
`repeat_copy`, `priority_access`, `dynamic_ngram`, `insertion_sort`), conditioned
by a one-hot task vector concatenated onto every input timestep
(`dl_techniques.models.neural_computer.ntm.model_multitask.NTMMultiTask`).

```bash
MPLBACKEND=Agg python -m train.ntm.train_multitask --help

MPLBACKEND=Agg python -m train.ntm.train_multitask \
    --epochs 100 --batch-size 64 --steps-per-epoch 1000 \
    --validation-steps 100 --memory-size 128 --memory-dim 20 \
    --controller-dim 256 --patience 50 --gpu 1
```

Flags (verbatim from `--help`; this trainer uses a **local** parser, so this is
the whole surface — there is no inherited base-parser tail):

| Flag | Default | Notes |
|------|---------|-------|
| `--epochs` | `100` | maximum training epochs |
| `--batch-size` | `64` | rows per training/validation batch |
| `--learning-rate` | `0.0001` | Adam learning rate |
| `--patience` | `50` | EarlyStopping patience; matches `MultitaskNTMConfig.patience` |
| `--steps-per-epoch` | `1000` | batches per training epoch |
| `--validation-steps` | `100` | batches per validation pass |
| `--clip-norm` | `1.0` | optimizer `clipnorm` |
| `--num-eval-samples` | `1000` | rows per task in the final evaluation |
| `--viz-frequency` | `5` | per-epoch figure cadence; epoch 1 is always drawn |
| `--viz-task` | `copy` | which task the addressing and memory figures are drawn for |
| `--num-viz-samples` | `16` | rows per task in the figures |
| `--no-figures` | off | skip every figure, per-epoch and end-of-run |
| `--memory-size` | `128` | memory slots (N) |
| `--memory-dim` | `20` | width of one memory slot (M) |
| `--controller-dim` | `256` | controller hidden width |
| `--controller-type` | `lstm` | `lstm`, `gru` or `feedforward` |
| `--num-read-heads` / `--num-write-heads` | `1` / `1` | |
| `--shift-range` | `3` | location-addressing shift width; must be a positive **odd** integer (`NTMConfig` validates) |
| `--max-seq-length` | `100` | timeline width every task is padded/truncated to |
| `--max-vector-size` | `16` | feature width every task is padded/truncated to |
| `--gpu` | `None` | GPU device index |

Every `MultitaskNTMConfig` field has a flag here. `--dataset`, `--image-size`,
`--weight-decay`, `--lr-schedule` and `--show-plots` do not exist on this
parser and are refused.

> **There is no `train_multitask_v2.py`.** `train_multitask.py` is the only
> multi-task trainer; a reference to a `v2` file is stale.

Ctrl-C during `fit` saves the partially trained model to
`<results_dir>/multitask_ntm_interrupted.keras` before returning.

The six tasks do not share a target type, so training uses a **task-aware
objective**: `binary_crossentropy` for the four 0/1 tasks (`copy`, `repeat_copy`,
`priority_access`, `dynamic_ngram`) and mean squared error for the two
real-valued ones (`associative_recall`, `insertion_sort`). The choice is made
per batch from the `task_id_in` input inside the model's `compute_loss`, since
one Keras output cannot carry two objectives. `evaluate_tasks` scores each task
with the matching metric (binary accuracy, or MSE).

Both trainers write to a repo-root `results/` directory created by
`train.common.create_callbacks`.

### 3. Benchmark suite — `run_benchmark_suite.py`

A thin CLI over `BenchmarkHarness`. It loads a saved `.keras` model, runs
`run_full_suite(...)` and writes a JSON report. No measurement lives here —
every metric comes from `harness.py` / `metrics.py`.

```bash
MPLBACKEND=Agg python -m train.ntm.run_benchmark_suite --help

MPLBACKEND=Agg python -m train.ntm.run_benchmark_suite \
    --checkpoint results/ntm_copy_.../final_model.keras \
    --benchmarks copy_task length_generalization \
    --output results/ntm_benchmarks --gpu 1
```

| Flag | Default | Notes |
|------|---------|-------|
| `--checkpoint` | *(required)* | path to the saved `.keras` model |
| `--output` | `results/ntm_benchmarks` | repo-root `results/` tree; never `src/results/` |
| `--benchmarks` | all six | subset of `copy_task`, `associative_recall`, `length_generalization`, `memory_capacity`, `scan`, `babi` |
| `--model-name` | checkpoint stem | name recorded in the report |
| `--gpu` | `None` | GPU device index |
| `--quiet` | off | sets `BenchmarkSuiteConfig.verbose=False`, which also silences the per-benchmark error log |

> **Expect most benchmarks to ERROR on any single-task checkpoint. That is the
> design, not a bug.** Each benchmark generates its own inputs with its own
> shape and arity: the copy task feeds one `(batch, T, vector_size + 2)` tensor,
> associative recall and memory capacity use a different feature width, SCAN
> uses its own encoded command length, and bAbI passes **two** inputs
> (story, question). A model trained for one of them cannot accept the others,
> so `model.predict` raises. `run_full_suite` contains each failure to its own
> benchmark, logs it with a traceback and keeps going — so a run against a
> copy-task model prints ~4 tracebacks and still writes a report
> with the 2 benchmarks it could run, then exits non-zero naming the 4 that
> produced no result (the report is short of what was requested). For a copy-shaped NTM (input `(23, 10)` →
> output `(23, 8)`): `copy_task` and
> `length_generalization` recorded; `associative_recall` and `memory_capacity`
> failed with `Matrix size-incompatible: In[0]: [32,13], In[1]: [18,128]`,
> `scan` with `expected shape=(None, 23, 10), found shape=(32, 7)`, and `babi`
> with `expects 1 input(s), but it received 2`. Pass `--benchmarks` to run only
> the ones your checkpoint is shaped for.

There is no `run_algorithmic_benchmark` entry in the suite: the method exists on
`BenchmarkHarness` but is not in `BENCHMARK_METHODS`, so neither `run_full_suite`
nor this CLI can reach it.

---

### Figures

Every run writes a figure suite into `<run>/visualizations/`, drawn on the BEST
checkpoint (`best_model.keras`) over the held-out split, with
`figures.json` beside them recording `written`, `failed` and the numbers the run
quotes. A figure that raises is logged and collected, never fatal: read
`failed` before reading a figure set. A per-epoch half is redrawn on the
`--viz-frequency` cadence into `visualizations/per_epoch/`; a failing per-epoch
figure is dropped and logged.

Shared code lives in `src/train/ntm/ntm_figures.py`.

| File | What it answers |
|------|-----------------|
| `copy_predictions.png` | input, target and prediction bit grids for a few sequences, the output phase outlined, plus the WORST rows (copy trainer) |
| `accuracy_by_position.png` | masked bit accuracy at each position inside the copied sequence: a model that copies the head and drops the tail is visible here (copy trainer) |
| `accuracy_by_timestep.png` | masked bit accuracy over the whole timeline, phases marked (copy trainer) |
| `addressing_heatmap.png` | the read and write weightings over time, `T x N`: the NTM paper's figure. A model that has learned the copy task scans its read head monotonically through the output phase |
| `memory_usage.png` | total read and write mass per memory slot, with the never-addressed slots marked |
| `length_generalization.png` | masked bit and sequence accuracy against sequence length, the trained length shaded (copy trainer; needs the dynamic time axis) |
| `per_task_metrics.png` | the six tasks' metrics side by side: binary accuracy and MSE are not comparable, so they are two panels (multi-task trainer) |
| `task_predictions.png` | one target/prediction example per task, the supervised timestep outlined (multi-task trainer) |
| `training_dashboard.png` | the house dashboard, with the epoch-0 baseline measured on the held-out split |
| `model_graph.*` | every trainer's shared picture of its own model (`train.common.ModelGraphCallback`) |

**What makes the addressing figures possible.** `keras.layers.RNN` reports only
the FINAL state, so the per-timestep read/write weighting is recovered by
stepping `NTMCell` the way the RNN does (`ntm_figures.collect_addressing`). A
weighting is a distribution over the slots (each step's mass sums to ~1), so
"dead slot" is a total-mass threshold (`DEAD_SLOT_THRESHOLD`), not an equality.

### Measured

Four runs, 2026-12-17, on an RTX 4090 (headline copy on an RTX 4070). "bit" and
"seq" are the held-out masked bit and exact-match sequence accuracy from
`evaluate_model` / the `figures.json` diagnostics; numbers are reproducible from
the commands above with `--seed 42`.

| run | dir | epochs | best val_loss | bit | seq | figures |
|-----|-----|-------:|--------------:|----:|----:|--------:|
| quick copy | `results/ntm_copy_task_20261217_120501` | 60 | 0.0275 | 0.975 | 0.348 | 6 |
| headline copy | `results/ntm_copy_task_20261217_121144` | 60 | 0.00001 | **1.000** | **1.000** | 6 |
| quick multi-task | `results/ntm_multitask_20261217_120501` | 27 | 0.0296 | - | - | 4 |
| headline multi-task | `results/ntm_multitask_20261217_121144` | 32 | 0.0276 | - | - | 4 |

Headline copy: 64x16 memory, 100-wide controller, seq 16, 20,000 rows, batch 64.

| task | headline multi-task | quick multi-task |
|------|--------------------:|-----------------:|
| `copy` (acc) | 0.825 | 0.792 |
| `repeat_copy` (acc) | 0.825 | 0.794 |
| `dynamic_ngram` (acc) | 0.940 | 0.938 |
| `priority_access` (acc) | 0.500 | 0.500 |
| `associative_recall` (MSE) | 0.0416 | 0.0439 |
| `insertion_sort` (MSE) | 0.0120 | 0.0263 |

What the figures and diagnostics say:

- **The headline copy model is exact, and its addressing is the paper's.** The
  write head scans one slot per input step, the read head points at a fixed slot
  while the input is presented and then scans the written slots during the output
  phase (`addressing_heatmap.png`). 64 slots, 0 dead write slots, mean write
  entropy 0.43 (near one-hot) against read entropy 0.69.
- **The quick copy model fails at ONE position.** Bit accuracy is 0.975 and only
  position 3 of the 8 copied bits is weak (0.838); every other position is
  ~1.0. Exact-match sequence accuracy is therefore 0.348 even though the model
  nearly copies every bit, which is exactly the distinction
  `accuracy_by_position.png` exists to show.
- **Length generalization is where the copy model is weakest.** The headline run
  is exact at its trained length; the quick run is 0.976 at length 8 but ~0.5
  bits at lengths 16 and 32 (`length_generalization.png`), i.e. it learned the
  training length rather than the algorithm.
- **`priority_access` is the multi-task ceiling.** It sits at 0.500 in both runs
  while the other five tasks learn; the task asks for a priority-ordered recall
  that one shared controller has not picked up at this scale.
- **The metric must be weighted.** The trainer compiles
  `weighted_metrics=[BinaryAccuracy]`, not `metrics`, so `val_acc` is the masked
  number. Measured on the same quick-copy run before the change: the plain metric
  read a best `val_acc` of 0.694 against a masked bit accuracy of 0.976, a
  number ~28 points low, because the unsupervised input-phase timesteps
  (target 0, trivially predicted) were scored.

### Reproduce

```bash
# Quick copy run (minutes on a 4090/4070): the tiny shape the learnability test
# uses, so the figures describe a model that actually copies.
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg .venv/bin/python -m train.ntm.train_ntm \
    --epochs 60 --batch-size 32 --learning-rate 1e-3 --patience 20 \
    --memory-size 16 --memory-dim 8 --controller-dim 32 \
    --sequence-length 8 --vector-size 6 --num-samples 4000 \
    --num-eval-samples 256 --no-epoch-analyzer --gpu 0

# Quick multi-task run (minutes): a small six-task frame.
CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg .venv/bin/python -m train.ntm.train_multitask \
    --epochs 60 --batch-size 32 --steps-per-epoch 100 --validation-steps 20 \
    --memory-size 32 --memory-dim 16 --controller-dim 64 \
    --max-seq-length 48 --max-vector-size 16 --learning-rate 1e-3 --patience 15 \
    --num-eval-samples 64 --num-viz-samples 8 --no-epoch-analyzer --gpu 0

# Headline copy run
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg .venv/bin/python -m train.ntm.train_ntm \
    --epochs 60 --batch-size 64 --learning-rate 1e-3 --patience 25 \
    --memory-size 64 --memory-dim 16 --controller-dim 100 \
    --sequence-length 16 --vector-size 8 --num-samples 20000 \
    --num-eval-samples 256 --gpu 0

# Headline multi-task run
CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg .venv/bin/python -m train.ntm.train_multitask \
    --epochs 60 --batch-size 32 --steps-per-epoch 200 --validation-steps 20 \
    --memory-size 64 --memory-dim 16 --controller-dim 64 \
    --max-seq-length 48 --max-vector-size 16 --learning-rate 1e-3 --patience 20 \
    --num-eval-samples 128 --num-viz-samples 16 --gpu 0
```

## Library surface without a caller

`run_benchmark_suite.py` (above) now drives `BenchmarkHarness.run_full_suite`,
`save_report`, `ScanGenerator`, `BabiGenerator` and the `evaluate_*` functions
end to end. What is genuinely caller-less:

- `create_benchmark_callbacks` (`harness.py`) — no entry point builds them.
- `BenchmarkHarness.run_algorithmic_benchmark` — implemented but absent from
  `BENCHMARK_METHODS`, so unreachable from the suite or the CLI.
- `BenchmarkHarness.get_keras_metrics` — nothing calls it.
- `CogsGenerator` and `CFQGenerator` (`compositional_generators.py`) — imported
  by `harness.py` but never used there; no benchmark consumes them.
- The stateful `keras.metrics.Metric` classes in `metrics.py` —
  `SequenceAccuracy`, `PerStepAccuracy`, `BitErrorRate`, `ExactMatchAccuracy`,
  plus `MemoryUtilizationMetric`. No trainer passes them to `compile()`:
  `train_ntm.py` compiles with `keras.metrics.BinaryAccuracy` and
  `train_multitask.py` with `keras.metrics.MeanSquaredError` plus the
  task-aware objective described above.

Note also that `train_ntm.py` keeps its own local `evaluate_model` rather than
calling `evaluate_copy_task` — two implementations of nearly the same
measurement, deliberately not unified.

> **Name collision.** `dl_techniques.metrics.sequence_metrics` also defines
> `SequenceAccuracy` and `BitErrorRate`. They are different classes from the ones
> here. Import explicitly.

---

## Data generators (used by the trainers)

```python
from train.ntm import CopyTaskGenerator, CopyTaskConfig

config = CopyTaskConfig(sequence_length=10, vector_size=8, delay_length=1)
data = CopyTaskGenerator(config).generate(num_samples=4)

data.inputs.shape    # (4, 23, 10)  -> 2*10 + 1 + 2 timesteps, 8 + 2 channels
data.targets.shape   # (4, 23, 8)
data.masks.shape     # (4, 23)      -> 1.0 only on the output phase
```

`TaskData` carries `inputs`, `targets`, optional `masks` and a `metadata` dict.
`masks` is **per timestep**, shape `(batch, steps)` — not per element. Anything
comparing it against a `(batch, steps, features)` prediction must broadcast it
across the last axis first.

Other generators in `data_generators.py`: `AssociativeRecallGenerator`,
`RepeatCopyGenerator`, `PriorityAccessGenerator`, `TraversalGenerator`,
`DynamicNGramGenerator`, `AlgorithmicTaskGenerator`.

```python
from train.ntm import AlgorithmicTaskGenerator, AlgorithmicTaskConfig

gen = AlgorithmicTaskGenerator(AlgorithmicTaskConfig(task_name="insertion_sort"))
gen.generate(num_samples=2, problem_size=8).inputs.shape   # (2, 8, 1)
```

## Evaluation functions

```python
from train.ntm import evaluate_copy_task

results = evaluate_copy_task(model, inputs, targets, masks)
results.metrics["sequence_accuracy"].value
results.metrics["per_step_accuracy"].value
results.metrics["bit_error_rate"].value
```

Also available: `evaluate_associative_recall`, `evaluate_babi_task`,
`compute_length_generalization_score`, `compute_capacity_degradation_curve`.

---

## Known limitations

Each of these is true of the code as it stands. They are the things most likely
to waste your afternoon.

**1. `evaluate_copy_task`'s `per_step_accuracy` / `bit_error_rate` are reduced
over masked-true (output-phase) elements only.** Reducing them over the whole
tensor instead dilutes them upward, because the masked-out positions are zeroed
on *both* sides and agree trivially — for the default `CopyTaskConfig` that is
roughly half the timeline. **Any number quoted from an older version of this
function is not comparable with what you get today.** `sequence_accuracy` is
deliberately unchanged: it is reduced over the full tensor precisely *because*
masked positions agree trivially, which is what makes it mean "the supervised
region matched exactly".

**2. `BabiGenerator` implements 10 of the 20 bAbI tasks, and says so.**
The implemented ids are 1, 2, 3, 6, 7, 8, 11, 15, 17, 19, held in one place as
`BabiGenerator.IMPLEMENTED_TASK_IDS` (derived from the task-generator map, so
the two cannot disagree). `BabiTaskConfig.task_ids` defaults to exactly that
set, and `BabiGenerator.__init__` raises `ValueError` listing every unsupported
id you asked for:

```
ValueError: bAbI tasks [4, 5, 9, 10, 12, 13, 14, 16, 18, 20] are not implemented.
Implemented task ids: [1, 2, 3, 6, 7, 8, 11, 15, 17, 19].
```

Neither `generate_all_tasks` nor `run_babi_benchmark` swallows that error, so a
short result dict is not a possible outcome. The consequence to know:
`run_babi_benchmark` does not swallow a model/benchmark **input-shape**
mismatch either; it aborts the bAbI benchmark loudly, contained by
`run_full_suite`'s own `except Exception`.

The other ten tasks remain unimplemented.

**3. `AlgorithmicTaskGenerator.SUPPORTED_TASKS` lists 10 tasks; only
`insertion_sort` is reachable from a trainer.** The other nine (`bubble_sort`,
`binary_search`, `linear_search`, `bfs`, `dfs`, `dijkstra`, `minimum`,
`maximum`, `reverse`) are implemented and constructible, but nothing in
`train_multitask.py`'s task map selects them.

**4. The SCAN generator is a small synthetic stand-in, not the released corpus.**
`ScanGenerator` builds its samples from an inline grammar — 446 command/action
pairs, action lengths `{1: 6, 2: 84, 3: 204, 4: 136, 6: 8, 8: 8}`. The real SCAN
release has ~20,900 pairs with action sequences up to 48 tokens. Treat any number
from this generator as a smoke signal, not a SCAN result.

Every split is non-degenerate, and a degenerate one raises rather than
returns. `(train, test)` sizes at the current grammar:

| `split_type` | train / test | Holds out |
|--------------|--------------|-----------|
| `simple` | 356 / 90 | a random 20% |
| `length` | 294 / 152 | action sequences longer than a **corpus-derived** threshold (`observed_max * 22 // 48`, the SCAN paper's train/max ratio); a hardcoded threshold this grammar can never exceed would return 446/0 |
| `add_prim_jump` | 288 / 158 | every composed command containing `jump` |
| `add_prim_turn_left` | 392 / 54 | every composed command containing `turn left` |
| `template_around_right` | 442 / **4** | the `<prim> around right` template |

An unrecognised `split_type` string raises `ValueError` naming the five
supported members; none of them silently aliases to `simple`.

> **`template_around_right` is a probe, not a peer split.** Its held-out side is
> exactly 4 samples (`walk|run|jump|look around right`) out of 446. That is the
> semantically correct hold-out for this grammar's template, and it is
> deliberately not widened — but 4 samples cannot produce a stable accuracy
> estimate. Use it to check that a model has *not* seen the template, not to
> quote an accuracy. The other four splits are large enough to report.

**5. `DynamicNGramGenerator` never sets `masks`.** `train_multitask.py` builds
one itself, zeroing the first two timesteps (n-gram warm-up context) and the
last one (the generator only fills targets for `t < sequence_length - 1`, so the
final row has no next token). If you consume this generator directly, you must
do the same or you will supervise undefined positions.

**6. Multi-task padding is lossy by construction.** `_pad_and_normalize`
truncates to `max_seq_length` (100) and `max_vector_size` (16). A task that
generates a longer or wider frame is silently clipped.

**7. `evaluate_tasks` in `train_multitask.py` evaluates
`config.num_eval_samples` (default 1000) rows per task in a single batch**, not
`batch_size` rows. That is a deliberate override so the logged count is the
evaluated count; it also means the end-of-run evaluation is ~15x the training
batch in memory.

---

## Tests

```bash
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg python -m pytest tests/test_train/test_ntm/ -q
# 143 passed, 1 skipped
```

Three files:

- `test_ntm_trainers.py` — the trainers' pure helpers, the argparse contract for
  all three entry points (`--help` exits 0 rather than starting a run, with a
  `setup_gpu` tripwire), one args→config assertion per `train_multitask.py`
  flag, the deterministic held-out split (`split_task_data`), the
  `--controller-type` values `NTMConfig` accepts, the task-aware objective
  (BCE vs MSE by task id) and the shape-safe, task-aware `evaluate_tasks`.
- `test_generators_scan_babi.py` — the SCAN and bAbI generators: per-split
  partition guards, the corpus-derived length threshold, the unknown-split
  raise, the bAbI construction refusal, task 19's non-degeneracy, the bAbI
  answer alignment in `evaluate_babi_task` (one prediction per sequence) and the
  SCAN action-span scoring in `run_scan_benchmark` (`<START>`/`<END>` excluded).
- `test_ntm_figures.py` — the figure suite on a tiny untrained model: every
  figure file, the addressing extractor's shapes and that each weighting sums to
  1, the masked metrics against a hand-computed case, and that a raising figure
  is collected in `failed` rather than fatal.
- `test_ntm_learnability.py` — the **one** convergence test. It is the `1 skipped`
  above: double-gated by `pytest.mark.slow` **and** an explicit
  `NTM_RUN_LEARNABILITY` opt-in, because this repo has no
  `addopts = -m "not slow"`, so the marker alone would drop a ~50 s GPU job into
  the default suite. To run it:

  ```bash
  CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg NTM_RUN_LEARNABILITY=1 \
      python -m pytest tests/test_train/test_ntm/test_ntm_learnability.py -m slow -v
  ```

  It trains a tiny NTM on the copy task to >90% validation bit accuracy. The
  **seed is pinned** deliberately: convergence is seed-sensitive in the failing
  direction (seeds 1234/99 crossed at epochs 26/22; seed 7 was still at 0.882
  after 250 epochs). Treat it as a "the NTM still learns" liveness guard, not a
  quality benchmark.

The layer-level and model-level suites are separate:

```bash
CUDA_VISIBLE_DEVICES=1 MPLBACKEND=Agg python -m pytest \
    tests/test_layers/test_memory/ tests/test_models/test_ntm/ -q
```

## See also

- `src/dl_techniques/models/neural_computer/ntm/README.md` — `NTMModel`, `create_ntm_variant`,
  `NTMMultiTask`.
- `src/dl_techniques/layers/memory/README.md` — `NTMCell`, `create_ntm`, and the
  underlying Graves addressing math.

## References

1. Graves, Wayne & Danihelka (2014). *Neural Turing Machines.* arXiv:1410.5401.
2. Graves et al. (2016). *Hybrid computing using a neural network with dynamic
   external memory* (DNC). Nature 538.
3. Lake & Baroni (2018). *Generalization without systematicity* (SCAN).
4. Kim & Linzen (2020). *COGS: A Compositional Generalization Challenge.*
5. Veličković et al. (2022). *The CLRS Algorithmic Reasoning Benchmark.*
6. Weston et al. (2015). *Towards AI-Complete Question Answering* (bAbI).
