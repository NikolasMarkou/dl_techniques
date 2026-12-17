"""
Multi-Task Neural Turing Machine (NTM) Training Script.

The single multi-task NTM trainer. Trains one NTM to perform six algorithmic
tasks simultaneously (copy, associative recall, repeat copy, priority access,
dynamic n-gram, insertion sort) via a task-conditioning one-hot vector that is
concatenated to every input sequence, so the controller can adapt its read and
write strategies per task.

A unified data generator interleaves batches from the individual task
generators and normalizes their heterogeneous shapes to a fixed
`max_seq_length` x `max_vector_size` frame, carrying a per-timestep mask so
padding is excluded from the loss and from the final metrics.

Usage:
    python -m train.ntm.train_multitask --help
    python -m train.ntm.train_multitask --epochs 100 --batch-size 64 --gpu 0
"""

import argparse
import json
import os

import keras
import numpy as np
from types import MethodType
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field, replace

from dl_techniques.utils.logger import logger
from dl_techniques.layers.memory.ntm_interface import NTMConfig
from dl_techniques.models.neural_computer.ntm.model_multitask import NTMMultiTask
from train.common import (
    setup_gpu,
    set_seeds,
    create_callbacks,
    save_training_history_json,
    TrainingDashboardCallback,
)
from train.common.callbacks import LearningRateLogger, best_checkpoint_path
from .ntm_figures import (
    fuse_task_input,
    mask_region,
    plot_addressing_heatmap,
    plot_memory_usage,
    plot_per_task_metrics,
    plot_task_predictions,
    render_multitask_figures,
    task_metrics,
)

from .data_generators import (
    CopyTaskGenerator, CopyTaskConfig,
    AssociativeRecallGenerator, AssociativeRecallConfig,
    RepeatCopyGenerator, PriorityAccessGenerator,
    DynamicNGramGenerator, AlgorithmicTaskGenerator,
    AlgorithmicTaskConfig, TaskData
)


@dataclass
class MultitaskNTMConfig:
    """Configuration for Multi-Task NTM Training."""
    memory_size: int = 128
    memory_dim: int = 20
    controller_dim: int = 256
    controller_type: str = "lstm"
    num_read_heads: int = 1
    num_write_heads: int = 1
    shift_range: int = 3
    epsilon: float = 1e-6
    max_seq_length: int = 100
    max_vector_size: int = 16
    batch_size: int = 64
    num_epochs: int = 100
    steps_per_epoch: int = 1000
    validation_steps: int = 100
    learning_rate: float = 1e-4
    clip_norm: float = 1.0
    patience: int = 50
    save_dir: str = "results/multitask_ntm"
    checkpoint_dir: str = "results/multitask_ntm/checkpoints"
    log_dir: str = "results/multitask_ntm/logs"
    num_eval_samples: int = 1000
    #: Seeds Python, NumPy and Keras (train.common.set_seeds) and the training
    #: task stream; the validation stream keeps its fixed seed 42.
    seed: int = 42
    task_map: Dict[str, int] = field(default_factory=lambda: {
        "copy": 0, "associative_recall": 1, "repeat_copy": 2,
        "priority_access": 3, "dynamic_ngram": 4, "insertion_sort": 5
    })

    @property
    def num_tasks(self) -> int:
        return len(self.task_map)


class UnifiedTaskGenerator(keras.utils.Sequence):
    """Unified Keras Sequence for multi-task data generation."""

    def __init__(self, config: MultitaskNTMConfig, mode: str = 'train') -> None:
        self.config = config
        self.mode = mode
        self.batch_size = config.batch_size
        self.steps = config.steps_per_epoch if mode == 'train' else config.validation_steps

        # The training stream follows `config.seed` through a derived seed, so it
        # never equals the fixed validation stream (seed 42) at any `--seed`.
        seed = 42 if mode == 'val' else int(
            np.random.SeedSequence([config.seed, 1]).generate_state(1)[0])
        self.rng = np.random.default_rng(seed)

        self.generators = {
            "copy": CopyTaskGenerator(CopyTaskConfig(sequence_length=10, vector_size=8, random_seed=seed)),
            "associative_recall": AssociativeRecallGenerator(AssociativeRecallConfig(num_items=6, key_size=8, value_size=8, random_seed=seed)),
            "repeat_copy": RepeatCopyGenerator(vector_size=8, random_seed=seed),
            "priority_access": PriorityAccessGenerator(vector_size=8, random_seed=seed),
            "dynamic_ngram": DynamicNGramGenerator(vocab_size=8, random_seed=seed),
            "insertion_sort": AlgorithmicTaskGenerator(AlgorithmicTaskConfig(task_name="insertion_sort", train_size=16, test_size=16, random_seed=seed))
        }

    def __len__(self) -> int:
        return self.steps

    def _generate_raw_data(self, task_key: str) -> TaskData:
        gen = self.generators[task_key]
        if task_key == "copy":
            return gen.generate(self.batch_size, sequence_length=self.rng.integers(5, 20))
        elif task_key == "associative_recall":
            return gen.generate(self.batch_size, num_items=self.rng.integers(2, 6))
        elif task_key == "repeat_copy":
            return gen.generate(self.batch_size, sequence_length=self.rng.integers(3, 8), num_repeats=self.rng.integers(2, 4))
        elif task_key == "priority_access":
            return gen.generate(self.batch_size, num_items=self.rng.integers(3, 10))
        elif task_key == "dynamic_ngram":
            seq_len = self.rng.integers(10, 30)
            data = gen.generate(self.batch_size, sequence_length=seq_len)
            if data.masks is None:
                mask = np.ones((self.batch_size, seq_len))
                # Leading positions: the first `n_gram_order` (2) tokens are the
                # warm-up context, drawn at random rather than predicted.
                mask[:, :2] = 0.0
                # Trailing position: DynamicNGramGenerator.generate only fills
                # `targets[i, t, :]` for `t < sequence_length - 1` (see
                # data_generators.py), so the last timestep's target row is all
                # zero -- there is no "next token" after the last one. Leaving it
                # supervised trains the model to predict "no token" and lets the
                # accuracy metric count that undefined position.
                mask[:, -1] = 0.0
                data.masks = mask
            return data
        elif task_key == "insertion_sort":
            return gen.generate(self.batch_size, problem_size=self.rng.integers(5, 16))
        else:
            raise ValueError(f"Unknown task key: {task_key}")

    def _pad_and_normalize(self, data: TaskData, task_key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        inputs_raw = data.inputs
        targets_raw = data.targets
        masks_raw = data.masks
        curr_batch, curr_seq, _ = inputs_raw.shape
        target_dim = targets_raw.shape[-1]

        if task_key == "associative_recall":
            seq_targets = np.zeros((curr_batch, curr_seq, target_dim), dtype=np.float32)
            seq_targets[:, -1, :] = targets_raw
            targets_raw = seq_targets
            masks_raw = np.zeros((curr_batch, curr_seq), dtype=np.float32)
            masks_raw[:, -1] = 1.0

        if task_key == "insertion_sort" and masks_raw is None:
            masks_raw = np.ones((curr_batch, curr_seq), dtype=np.float32)

        max_seq = self.config.max_seq_length
        max_vec = self.config.max_vector_size

        inputs_padded = np.zeros((curr_batch, max_seq, max_vec), dtype=np.float32)
        targets_padded = np.zeros((curr_batch, max_seq, max_vec), dtype=np.float32)
        masks_padded = np.zeros((curr_batch, max_seq), dtype=np.float32)

        limit_seq = min(curr_seq, max_seq)
        limit_in_dim = min(inputs_raw.shape[-1], max_vec)
        limit_out_dim = min(target_dim, max_vec)

        inputs_padded[:, :limit_seq, :limit_in_dim] = inputs_raw[:, :limit_seq, :limit_in_dim]
        targets_padded[:, :limit_seq, :limit_out_dim] = targets_raw[:, :limit_seq, :limit_out_dim]

        if masks_raw is not None:
            masks_padded[:, :limit_seq] = masks_raw[:, :limit_seq]
        else:
            masks_padded[:, :limit_seq] = 1.0

        return inputs_padded, targets_padded, masks_padded

    def __getitem__(self, index: int) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        task_key = self.rng.choice(list(self.config.task_map.keys()))
        task_id = self.config.task_map[task_key]
        data = self._generate_raw_data(task_key)
        inputs, targets, masks = self._pad_and_normalize(data, task_key)

        task_one_hot = np.zeros((self.batch_size, self.config.num_tasks), dtype=np.float32)
        task_one_hot[:, task_id] = 1.0

        return {"sequence_in": inputs, "task_id_in": task_one_hot}, targets, masks


def create_generators(config: MultitaskNTMConfig) -> Tuple[UnifiedTaskGenerator, UnifiedTaskGenerator]:
    logger.info("Initializing task generators...")
    return UnifiedTaskGenerator(config, mode='train'), UnifiedTaskGenerator(config, mode='val')


def create_multitask_ntm_model(config: MultitaskNTMConfig) -> keras.Model:
    """Create the Multi-Task NTM Keras model."""
    ntm_config = NTMConfig(
        memory_size=config.memory_size, memory_dim=config.memory_dim,
        controller_dim=config.controller_dim, controller_type=config.controller_type,
        num_read_heads=config.num_read_heads, num_write_heads=config.num_write_heads,
        shift_range=config.shift_range, epsilon=config.epsilon
    )

    seq_input = keras.Input(shape=(config.max_seq_length, config.max_vector_size), name="sequence_in")
    task_input = keras.Input(shape=(config.num_tasks,), name="task_id_in")

    ntm_model = NTMMultiTask(ntm_config=ntm_config, output_dim=config.max_vector_size, num_tasks=config.num_tasks)
    outputs = ntm_model([seq_input, task_input])
    final_output = keras.layers.Activation("sigmoid", name="output_sigmoid")(outputs)

    model = keras.Model(inputs=[seq_input, task_input], outputs=final_output, name="multitask_ntm")
    logger.info(f"Model built with {model.count_params():,} parameters.")
    return model


def compile_model(model: keras.Model, config: MultitaskNTMConfig) -> None:
    """Compile the model with an objective that depends on the batch's task.

    The six tasks do not share a target type: ``copy``, ``repeat_copy``,
    ``priority_access`` and ``dynamic_ngram`` emit 0/1 arrays and want a
    cross-entropy, while ``associative_recall`` and ``insertion_sort`` emit real
    values and want a regression loss. A single `binary_crossentropy` (what this
    used to pass) trained the continuous tasks to threshold their outputs.

    Keras has no per-example loss function for one output whose objective is a
    function of the input, so the objective is dispatched inside
    :meth:`keras.Model.compute_loss`, reading the one-hot ``task_id_in`` that
    every batch carries. ``loss=None`` keeps the dispatch out of the saved
    compile config; a reloaded checkpoint is scored through :func:`evaluate_tasks`,
    which is task-aware, not through ``fit``.

    :param model: The multi-task NTM to compile.
    :param config: Training configuration (optimizer knobs and task map).
    """
    optimizer = keras.optimizers.Adam(learning_rate=config.learning_rate, clipnorm=config.clip_norm)
    model.compile(
        optimizer=optimizer,
        loss=None,
        # WEIGHTED: `masks` arrives as `sample_weight`, and only a weighted metric
        # is gated by it. A plain one dilutes itself with the zero-padding.
        weighted_metrics=[keras.metrics.MeanSquaredError(name="mse")],
    )
    model.compute_loss = MethodType(make_task_aware_loss(config), model)


#: Tasks whose targets are real values rather than 0/1 labels. These must be
#: trained with a regression objective and scored with MSE, not BCE/accuracy.
CONTINUOUS_TASKS = frozenset({"associative_recall", "insertion_sort"})


def _continuous_task_row(config: MultitaskNTMConfig) -> np.ndarray:
    """Return a ``(num_tasks,)`` 0/1 row flagging the continuous tasks.

    :param config: Configuration whose ``task_map`` names the tasks.
    :return: Ones at the ids of the continuous tasks, zeros elsewhere.
    """
    row = np.zeros(config.num_tasks, dtype=np.float32)
    for name, task_id in config.task_map.items():
        if name in CONTINUOUS_TASKS:
            row[task_id] = 1.0
    return row


def make_task_aware_loss(config: MultitaskNTMConfig):
    """Build a ``compute_loss`` that selects BCE or MSE per batch's task id.

    :param config: Configuration whose ``task_map`` names the tasks.
    :return: A function with :meth:`keras.Model.compute_loss`'s signature.
    """
    continuous_row = keras.ops.convert_to_tensor(_continuous_task_row(config))

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
        if isinstance(x, dict):
            task_one_hot = x["task_id_in"]
        elif isinstance(x, (list, tuple)) and len(x) == 2:
            task_one_hot = x[1]
        else:
            raise ValueError(
                "The task-aware objective needs the `task_id_in` input to choose "
                "between BCE and MSE; pass inputs=[sequence_in, task_id_in]."
            )

        target_rank = len(y.shape)

        # Soft one-hot times the 0/1 row: 1.0 exactly for a continuous task.
        is_continuous = keras.ops.sum(task_one_hot * continuous_row, axis=-1)
        for _ in range(target_rank - 1):
            is_continuous = keras.ops.expand_dims(is_continuous, axis=-1)

        bce = keras.ops.binary_crossentropy(y, y_pred)
        mse = keras.ops.square(y - y_pred)
        per_element = is_continuous * mse + (1.0 - is_continuous) * bce

        if sample_weight is not None:
            for _ in range(target_rank - len(sample_weight.shape)):
                sample_weight = keras.ops.expand_dims(sample_weight, axis=-1)
            per_element = per_element * sample_weight

        return keras.ops.mean(per_element)

    return compute_loss


def build_eval_batches(config: MultitaskNTMConfig, batch_size: int):
    """One held-out batch per task, in the task-map order, for the figures.

    Drawn from a fresh ``mode='val'`` generator, whose seed is fixed at 42, so
    the rows are the same on every call and the per-epoch and end-of-run
    figures are comparable. This does NOT reuse the trainer's validation
    generator: drawing from that one would perturb the batches ``fit`` sees.

    :param config: Training configuration.
    :param batch_size: Rows per task.
    :return: ``[(task_name, inputs, task_id, targets, masks), ...]``.
    """
    eval_config = replace(config, batch_size=batch_size)
    generator = UnifiedTaskGenerator(eval_config, mode='val')
    batches = []
    for task_name, task_id in eval_config.task_map.items():
        raw_data = generator._generate_raw_data(task_name)
        inputs, targets, masks = generator._pad_and_normalize(raw_data, task_name)
        batches.append((task_name, inputs, task_id, targets, masks))
    return batches


class MultitaskVisualizationCallback(keras.callbacks.Callback):
    """Redraw the cheap multi-task figures on a cadence while training runs.

    Epoch 1 (index 0) is always drawn, then every ``frequency`` epochs. The
    expensive end-of-run set (drawn once, on the best weights) belongs to
    :func:`render_multitask_figures`.

    :param batches: Held-out batches from :func:`build_eval_batches`.
    :param num_tasks: Width of the one-hot task vector.
    :param results_dir: The run directory; figures go to ``visualizations/per_epoch``.
    :param viz_task: Which task's addressing is drawn.
    :param frequency: Draw every N epochs.
    :param seed: Seed kept for parity with the single-task suite.
    """

    def __init__(self, batches, num_tasks, results_dir, viz_task="copy", frequency=5, seed=0):
        super().__init__()
        self.batches = list(batches)
        self.num_tasks = num_tasks
        self.continuous = set(CONTINUOUS_TASKS)
        self.viz_task = viz_task
        self.frequency = max(1, int(frequency))
        self.seed = seed
        self.vis_dir = os.path.join(results_dir, "visualizations", "per_epoch")
        os.makedirs(self.vis_dir, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        """Draw the per-epoch set on the cadence; a failure is logged, never raised."""
        if (epoch + 1) % self.frequency != 0 and epoch != 0:
            return
        stem = os.path.join(self.vis_dir, f"epoch_{epoch + 1:03d}")
        try:
            metrics = task_metrics(self.model, self.batches, self.continuous, self.num_tasks)
            plot_per_task_metrics(metrics, self.continuous, f"{stem}_per_task_metrics.png")
            plot_task_predictions(self.model, self.batches, f"{stem}_task_predictions.png",
                                  self.num_tasks, self.continuous)
            by_name = {row[0]: row for row in self.batches}
            if self.viz_task in by_name:
                _, sequence, task_id, _, masks = by_name[self.viz_task]
                features = fuse_task_input(sequence[:2], self.num_tasks, task_id)
                plot_addressing_heatmap(self.model, features, f"{stem}_addressing.png",
                                        window=mask_region(masks[:2]), title=self.viz_task)
        except Exception as exc:  # a per-epoch figure is optional and must not stop training
            logger.warning(f"a per-epoch figure failed at epoch {epoch + 1}: {type(exc).__name__}: {exc}")


def train_multitask_ntm(
    config: MultitaskNTMConfig,
    *,
    figures: bool = True,
    viz_frequency: int = 5,
    viz_task: str = "copy",
    viz_batch: int = 16,
    analyzer: bool = True,
) -> Tuple[keras.Model, Optional[keras.callbacks.History]]:
    """Execute the full training pipeline.

    Trains, saves the final weights, writes the history JSON, then scores and
    draws the figures on the BEST checkpoint.

    :param config: Training configuration.
    :param figures: Whether to draw the per-epoch and end-of-run figures.
    :param viz_frequency: Per-epoch figure cadence.
    :param viz_task: Which task's addressing/memory figures to draw.
    :param viz_batch: Rows per task for the figures.
    :param analyzer: Whether to attach the per-epoch WeightWatcher/ModelAnalyzer pass.
    :return: ``(model, history)``. On Ctrl-C the partially trained model is saved
        and the interrupt propagates (no evaluation).
    """
    train_gen, val_gen = create_generators(config)
    model = create_multitask_ntm_model(config)
    compile_model(model, config)

    batches = build_eval_batches(config, viz_batch) if figures else []
    if batches:
        sample_sequence, sample_task = batches[0][1][:2], batches[0][2]
        graph_sample = {
            "sequence_in": sample_sequence,
            "task_id_in": np.eye(config.num_tasks, dtype=np.float32)[
                np.full(len(sample_sequence), sample_task)
            ],
        }
    else:
        graph_sample = None

    callbacks, results_dir = create_callbacks(
        model_name="multitask",
        results_dir_prefix="ntm",
        monitor="val_loss",
        patience=config.patience,
        use_lr_schedule=False,
        include_analyzer=analyzer,
        model_graph_sample=graph_sample,
    )

    # `lr` must be in `logs` before the CSV logger and the dashboard read it.
    callbacks.insert(0, LearningRateLogger(at_epoch_start=True))

    if figures:
        callbacks.append(
            MultitaskVisualizationCallback(
                batches, config.num_tasks, results_dir, viz_task, viz_frequency
            )
        )

    # A dedicated validation generator for the epoch-0 baseline: evaluating the
    # trainer's own `val_gen` here would advance the batches `fit` then sees.
    baseline_gen = UnifiedTaskGenerator(config, mode='val')

    def untrained_metrics(probe_model):
        """The epoch-0 validation loss, on the same fixed stream the run validates on."""
        metrics = probe_model.evaluate(
            baseline_gen, steps=config.validation_steps, verbose=0, return_dict=True
        )
        return {"loss": float(metrics["loss"])}

    callbacks.append(TrainingDashboardCallback(
        out_path=os.path.join(results_dir, 'visualizations', 'training_dashboard.png'),
        baseline_fn=untrained_metrics,
        title=f"multi-task NTM ({config.num_tasks} tasks, seed {config.seed})",
    ))

    logger.info("Starting training...")
    try:
        history = model.fit(train_gen, validation_data=val_gen, epochs=config.num_epochs, callbacks=callbacks, verbose=1)
    except KeyboardInterrupt:
        # Save-on-interrupt: without this a Ctrl-C on a long run discards every
        # epoch trained since the last ModelCheckpoint write.
        interrupted_path = f"{results_dir}/multitask_ntm_interrupted.keras"
        model.save(interrupted_path)
        logger.warning(f"Training interrupted by user. Model saved to {interrupted_path}")
        # The interrupt still ends the run: no evaluation, and a non-zero exit.
        raise

    final_path = f"{results_dir}/multitask_ntm_final.keras"
    model.save(final_path)
    logger.info(f"Final model saved to {final_path}")

    # The per-epoch history as JSON, after the save (the ordering census). A
    # caller whose `fit` returned no History (a stub) has nothing to record.
    if history is not None:
        save_training_history_json(history, results_dir)

    # Score and draw on the BEST weights: the last epoch is not the selected model.
    best_model = model
    best_path = best_checkpoint_path(results_dir)
    if os.path.exists(best_path):
        best_model = keras.models.load_model(best_path)
        logger.info("Loaded best checkpoint for evaluation and figures")

    results = evaluate_tasks(best_model, config)

    if figures:
        vis_dir = os.path.join(results_dir, "visualizations")
        os.makedirs(vis_dir, exist_ok=True)
        rendered = render_multitask_figures(
            best_model, results, batches, CONTINUOUS_TASKS, config.num_tasks, vis_dir,
            viz_task=viz_task, seed=config.seed,
        )
        with open(os.path.join(vis_dir, "figures.json"), "w") as handle:
            json.dump(
                {
                    "written": [os.path.basename(path) for path in rendered["written"]],
                    "failed": rendered["failed"],
                    "diagnostics": rendered["diagnostics"],
                },
                handle, indent=1, default=float,
            )
        if rendered["failed"]:
            logger.warning(f"{len(rendered['failed'])} figure(s) failed: {sorted(rendered['failed'])}")

    return model, history


def evaluate_tasks(model: keras.Model, config: MultitaskNTMConfig) -> Dict[str, float]:
    """Evaluate the model on every task, with the metric that task needs.

    ``associative_recall`` and ``insertion_sort`` carry real-valued targets, so
    they are scored with MSE; the four 0/1 tasks are scored with binary
    accuracy. The per-timestep mask is broadcast across the output axis so it
    selects whole ``(timestep, feature)`` cells from the
    ``(batch, steps, features)`` predictions.

    :param model: Trained model exposing ``predict(inputs, verbose=...)``.
    :param config: Training configuration; ``num_eval_samples`` sizes the batch.
    :return: A ``{task_name: metric}`` mapping.
    """
    logger.info(f"Evaluating on {config.num_eval_samples} samples per task...")
    # DECISION plan-2026-08-03T130803-4c570ee4/D-007
    # The evaluation generator draws `num_eval_samples` rows, not `batch_size`
    # ones: every generator in UnifiedTaskGenerator sizes its output from
    # `config.batch_size`, so the eval sample count has to arrive that way for
    # the log line above to be true.
    # Do NOT "simplify" this back to `UnifiedTaskGenerator(config, ...)` and do
    # NOT delete `num_eval_samples`: this evaluation is a ONE-SHOT batch, so the
    # only thing separating an honest eval size from the training batch size is
    # this override. Reverting either half re-creates a log line that asserts a
    # sample count the code never used. See decisions.md D-007.
    eval_config = replace(config, batch_size=config.num_eval_samples)
    eval_gen = UnifiedTaskGenerator(eval_config, mode='val')
    results: Dict[str, float] = {}

    for task_name, task_id in eval_config.task_map.items():
        raw_data = eval_gen._generate_raw_data(task_name)
        inputs, targets, masks = eval_gen._pad_and_normalize(raw_data, task_name)

        task_one_hot = np.zeros((eval_config.batch_size, eval_config.num_tasks), dtype=np.float32)
        task_one_hot[:, task_id] = 1.0

        preds = np.asarray(
            model.predict({"sequence_in": inputs, "task_id_in": task_one_hot}, verbose=0)
        )

        # Broadcast the per-timestep mask to the prediction's (batch, steps,
        # features) shape before using it as an element mask.
        element_mask = np.broadcast_to(
            masks.astype(bool)[:, :, None], preds.shape
        )
        preds_flat = preds[element_mask]
        targets_flat = targets[element_mask]

        if preds_flat.size == 0:
            logger.warning(f"Task: {task_name:<20} | no supervised elements")
            results[task_name] = float("nan")
            continue

        if task_name in CONTINUOUS_TASKS:
            mse = float(np.mean((preds_flat - targets_flat) ** 2))
            logger.info(f"Task: {task_name:<20} | MSE: {mse:.6f}")
            results[task_name] = mse
        else:
            accuracy = float(np.mean((preds_flat > 0.5).astype(float) == targets_flat))
            logger.info(f"Task: {task_name:<20} | Acc: {accuracy:.4f} | Error: {1.0 - accuracy:.4f}")
            results[task_name] = accuracy

    return results


def parse_arguments() -> argparse.Namespace:
    """Build and run the trainer's command-line parser.

    # DECISION plan-2026-08-03T161943-02be1d7e/D-005
    This is a LOCAL parser (`src/train/AGENTS.md` Pattern 2), not
    `train.common.create_base_argument_parser`. Do NOT "restore" the shared
    parser here: it has no opt-out, so it forced five flags this trainer never
    reads (`--dataset`, `--image-size`, `--weight-decay`, `--lr-schedule`,
    `--show-plots`) onto the CLI as silent no-ops, while six
    `MultitaskNTMConfig` fields had no flag at all. The rule this file must keep
    is that EVERY flag below is forwarded into the `MultitaskNTMConfig(...)`
    call in `main()` — an unforwarded flag is a silent no-op, which is the bug
    class this parser exists to remove. `tests/test_train/test_ntm/
    test_ntm_trainers.py::TestPatternTwoArgumentSurface` pins both halves; do
    not delete it. See decisions.md D-005.

    :return: The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train Multi-Task NTM",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Training loop
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs.')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Rows per training/validation batch.')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                        help='Adam learning rate.')
    parser.add_argument('--patience', type=int, default=50,
                        help='EarlyStopping patience, in epochs.')
    parser.add_argument('--steps-per-epoch', type=int, default=1000,
                        help='Batches drawn per training epoch.')
    parser.add_argument('--validation-steps', type=int, default=100,
                        help='Batches drawn per validation pass.')
    parser.add_argument('--clip-norm', type=float, default=1.0,
                        help='Global gradient-norm clip.')
    parser.add_argument('--num-eval-samples', type=int, default=1000,
                        help='Rows drawn per task for the final evaluation.')
    parser.add_argument('--viz-frequency', type=int, default=5, dest='viz_frequency',
                        help='Draw the per-epoch figures every N epochs (epoch 1 is always drawn).')
    parser.add_argument('--viz-task', type=str, default='copy', dest='viz_task',
                        choices=list(MultitaskNTMConfig().task_map.keys()),
                        help='Which task the addressing and memory figures are drawn for.')
    parser.add_argument('--num-viz-samples', type=int, default=16, dest='num_viz_samples',
                        help='Rows per task in the figures.')
    parser.add_argument('--no-figures', action='store_true', dest='no_figures',
                        help='Skip every figure, per-epoch and end-of-run.')
    parser.add_argument('--no-epoch-analyzer', action='store_true', dest='no_epoch_analyzer',
                        help='Skip the per-epoch WeightWatcher/ModelAnalyzer pass (speeds up sweeps).')
    # NTM architecture
    parser.add_argument('--memory-size', type=int, default=128,
                        help='Number of memory slots (N).')
    parser.add_argument('--memory-dim', type=int, default=20,
                        help='Width of each memory slot (M).')
    parser.add_argument('--controller-dim', type=int, default=256,
                        help='Controller hidden width.')
    parser.add_argument('--controller-type', type=str, default='lstm',
                        choices=['lstm', 'gru', 'feedforward'],
                        help='NTM controller cell type.')
    parser.add_argument('--num-read-heads', type=int, default=1,
                        help='Number of NTM read heads.')
    parser.add_argument('--num-write-heads', type=int, default=1,
                        help='Number of NTM write heads.')
    parser.add_argument('--shift-range', type=int, default=3,
                        help='Location-addressing shift width; must be a '
                             'positive ODD integer (NTMConfig validates this).')
    # Task frame
    parser.add_argument('--max-seq-length', type=int, default=100,
                        help='Timeline width every task is padded/truncated to.')
    parser.add_argument('--max-vector-size', type=int, default=16,
                        help='Feature width every task is padded/truncated to.')
    # Device
    parser.add_argument('--gpu', type=int, default=None,
                        help='GPU device index.')
    parser.add_argument('--seed', type=int, default=MultitaskNTMConfig.seed,
                        help='Seed for Python, NumPy and Keras (train.common.set_seeds), and the training task stream')
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    setup_gpu(args.gpu)

    config = MultitaskNTMConfig(
        seed=args.seed,
        memory_size=args.memory_size,
        memory_dim=args.memory_dim,
        controller_dim=args.controller_dim,
        controller_type=args.controller_type,
        num_read_heads=args.num_read_heads,
        num_write_heads=args.num_write_heads,
        shift_range=args.shift_range,
        max_seq_length=args.max_seq_length,
        max_vector_size=args.max_vector_size,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        validation_steps=args.validation_steps,
        learning_rate=args.learning_rate,
        clip_norm=args.clip_norm,
        patience=args.patience,
        num_eval_samples=args.num_eval_samples,
    )
    set_seeds(config.seed)
    logger.info(f"Tasks: {list(config.task_map.keys())}, Memory: {config.memory_size}x{config.memory_dim}, "
                f"Batch: {config.batch_size}, Epochs: {config.num_epochs}")

    try:
        train_multitask_ntm(
            config,
            figures=not args.no_figures,
            viz_frequency=args.viz_frequency,
            viz_task=args.viz_task,
            viz_batch=args.num_viz_samples,
            analyzer=not args.no_epoch_analyzer,
        )
    except Exception as e:
        logger.error(f"An error occurred: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
