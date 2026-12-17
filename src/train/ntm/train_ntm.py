"""Neural Turing Machine training on the copy task.

Follows the repo's documented Pattern 2 (a local ``argparse``): this trainer
does not use ``load_dataset`` -- it generates the copy task itself -- so the
shared ``create_base_argument_parser`` contributed five flags it never read.
"""

import argparse
import json
import os
from typing import List, Optional

import keras
import numpy as np

from train.common import (
    setup_gpu,
    set_seeds,
    create_callbacks,
    save_training_history_json,
    TrainingDashboardCallback,
)
from train.common.callbacks import LearningRateLogger, best_checkpoint_path
from dl_techniques.utils.logger import logger
from dl_techniques.layers.memory import create_ntm
from . import CopyTaskGenerator, CopyTaskConfig, TaskData
from .ntm_figures import (
    mask_region,
    plot_accuracy_by_position,
    plot_addressing_heatmap,
    plot_copy_predictions,
    render_final_figures,
)


# =====================================================================
# Training Pipeline
# =====================================================================

def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Build and run this trainer's command-line parser.

    :param argv: Argument list to parse. Uses ``sys.argv[1:]`` when None.
    :return: The parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Train NTM on copy task")

    # DECISION plan-2026-08-03T161943-02be1d7e/D-017
    # Do NOT restore `create_base_argument_parser` here to "share the common
    # flags". It has no opt-out, so it re-adds --dataset, --image-size,
    # --weight-decay, --lr-schedule and --show-plots, none of which this script
    # reads: `grep -c "args.<flag>"` was 0 for all five while they parsed
    # cleanly, so `--weight-decay 0.05` silently did nothing. The four flags
    # below are the only ones this trainer used from it, restated with the same
    # defaults. See decisions.md D-017.
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=1e-3,
                        help='Initial learning rate')
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience')
    parser.add_argument('--gpu', type=int, default=None,
                        help='GPU device index to use (default: all GPUs)')

    parser.add_argument('--memory-size', type=int, default=128)
    parser.add_argument('--memory-dim', type=int, default=20)
    parser.add_argument('--controller-dim', type=int, default=100)
    parser.add_argument('--controller-type', type=str, default='lstm',
                        choices=['lstm', 'gru', 'feedforward'],
                        help='NTM controller cell type. The same three values '
                             'NTMConfig accepts; note "mlp" is not one of them.')
    parser.add_argument('--num-read-heads', type=int, default=1)
    parser.add_argument('--num-write-heads', type=int, default=1)
    parser.add_argument('--sequence-length', type=int, default=20)
    parser.add_argument('--vector-size', type=int, default=8)
    parser.add_argument('--num-samples', type=int, default=100000)
    parser.add_argument('--clip-norm', type=float, default=1.0)
    parser.add_argument('--validation-split', type=float, default=0.1)
    parser.add_argument('--num-eval-samples', type=int, default=20)
    parser.add_argument('--success-threshold', type=float, default=0.9)
    parser.add_argument('--viz-frequency', type=int, default=5, dest='viz_frequency',
                        help='Draw the per-epoch figures every N epochs (epoch 1 is always drawn).')
    parser.add_argument('--num-viz-samples', type=int, default=64, dest='num_viz_samples',
                        help='Rows per length in the length-generalization figure.')
    parser.add_argument('--no-figures', action='store_true', dest='no_figures',
                        help='Skip every figure, per-epoch and end-of-run.')
    parser.add_argument('--no-epoch-analyzer', action='store_true', dest='no_epoch_analyzer',
                        help='Skip the per-epoch WeightWatcher/ModelAnalyzer pass (speeds up sweeps).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed for Python, NumPy and Keras (train.common.set_seeds), and the copy-task data')
    return parser.parse_args(argv)


def main():
    args = parse_arguments()

    if CopyTaskGenerator is None:
        logger.error("Cannot proceed without CopyTaskGenerator.")
        return

    setup_gpu(args.gpu)
    set_seeds(args.seed)

    # Generate data
    logger.info("Generating Copy Task data...")
    config = CopyTaskConfig(
        sequence_length=args.sequence_length,
        vector_size=args.vector_size,
        num_samples=args.num_samples,
        random_seed=args.seed,
    )
    generator = CopyTaskGenerator(config)
    data = generator.generate()
    logger.info(f"Input: {data.inputs.shape}, Target: {data.targets.shape}")

    # Hold out a real evaluation split. The previous version fitted with
    # `validation_split=...` and then scored `evaluate_model` on the SAME
    # `data`, so every "evaluation" row had already been trained on.
    train_data, eval_data = split_task_data(data, args.validation_split, args.seed)
    logger.info(
        f"Split: {len(train_data.inputs)} train / {len(eval_data.inputs)} held-out eval"
    )

    # Build model. The time axis is DYNAMIC (`None`), so the length-generalization
    # figure can feed sequences longer than the ones seen in training; the RNN
    # (`unroll=False`) and the cell's ops both accept it.
    seq_len = data.inputs.shape[1]
    input_dim = data.inputs.shape[2]
    output_dim = data.targets.shape[2]

    inputs = keras.Input(shape=(None, input_dim), name="input_sequence")
    ntm_layer = create_ntm(
        memory_size=args.memory_size, memory_dim=args.memory_dim, output_dim=output_dim,
        controller_dim=args.controller_dim, controller_type=args.controller_type,
        num_read_heads=args.num_read_heads, num_write_heads=args.num_write_heads,
        return_sequences=True,
    )
    x = ntm_layer(inputs)
    outputs = keras.layers.Activation('sigmoid', name="binary_output")(x)
    model = keras.Model(inputs, outputs, name="ntm_copy_task")

    # Compile. The accuracy metric is WEIGHTED, not plain: `masks` is supplied as
    # `sample_weight`, and only a weighted metric is gated by it. A plain metric
    # scores the unsupervised input-phase timesteps too (target 0, trivially
    # predicted), which reads as a much worse number than the model is -- the
    # learnability test pinned this rule for the same reason.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate, clipnorm=args.clip_norm),
        loss='binary_crossentropy',
        weighted_metrics=[keras.metrics.BinaryAccuracy(name="acc")],
    )
    model.summary()

    # Callbacks. The model graph is drafted from a real held-out batch.
    callbacks, results_dir = create_callbacks(
        model_name="copy_task",
        results_dir_prefix="ntm",
        monitor="val_loss",
        patience=args.patience,
        use_lr_schedule=False,
        include_analyzer=not args.no_epoch_analyzer,
        model_graph_sample=eval_data.inputs[:2],
    )

    # `lr` must be in `logs` before the CSV logger and the dashboard read it.
    callbacks.insert(0, LearningRateLogger(at_epoch_start=True))

    if not args.no_figures:
        callbacks.append(
            NTMVisualizationCallback(eval_data, results_dir, args.viz_frequency, args.seed)
        )

    def untrained_metrics(probe_model):
        """The epoch-0 baseline the dashboard draws, on the SAME held-out split the run validates on."""
        metrics = probe_model.evaluate(
            eval_data.inputs, eval_data.targets, sample_weight=eval_data.masks,
            batch_size=args.batch_size, verbose=0, return_dict=True,
        )
        return {"loss": float(metrics["loss"]), "accuracy": float(metrics.get("acc", float("nan")))}

    # Last: it reads logs['lr'] and accumulates its own history.
    callbacks.append(TrainingDashboardCallback(
        out_path=os.path.join(results_dir, 'visualizations', 'training_dashboard.png'),
        baseline_fn=untrained_metrics,
        title=f"copy task (seq {args.sequence_length}, {args.controller_type}, seed {args.seed})",
    ))

    # Train. Validation is the held-out split, so `val_loss` -- which both
    # EarlyStopping and ModelCheckpoint monitor -- measures unseen rows.
    if train_data.masks is not None and eval_data.masks is not None:
        validation_data = (eval_data.inputs, eval_data.targets, eval_data.masks)
    else:
        validation_data = (eval_data.inputs, eval_data.targets)

    logger.info("Starting training...")
    history = model.fit(
        train_data.inputs, train_data.targets, sample_weight=train_data.masks,
        batch_size=args.batch_size, epochs=args.epochs,
        validation_data=validation_data,
        callbacks=callbacks, verbose=1,
    )

    final_path = f"{results_dir}/final_model.keras"
    model.save(final_path)
    logger.info(f"Final model saved to {final_path}")

    # The per-epoch history as JSON, beside training_log.csv. Written AFTER the
    # model save (the ordering census), so a failed write never costs the weights.
    save_training_history_json(history, results_dir)

    # Score and draw on the BEST weights: the last epoch is not the selected model.
    best_path = best_checkpoint_path(results_dir)
    best_model = model
    if os.path.exists(best_path):
        best_model = keras.models.load_model(best_path)
        logger.info("Loaded best checkpoint for evaluation and figures")

    if len(eval_data.inputs) == 0:
        logger.warning("No held-out samples to evaluate on; skipping final evaluation.")
        results = None
    else:
        results = evaluate_model(
            best_model, eval_data, num_eval=args.num_eval_samples,
            success_threshold=args.success_threshold,
        )

    figures = None
    if not args.no_figures:
        vis_dir = os.path.join(results_dir, "visualizations")
        os.makedirs(vis_dir, exist_ok=True)
        figures = render_final_figures(
            best_model, eval_data, vis_dir,
            generator=CopyTaskGenerator(config),
            train_length=args.sequence_length,
            history=dict(history.history),
            num_length_samples=args.num_viz_samples,
            seed=args.seed,
        )
        with open(os.path.join(vis_dir, "figures.json"), "w") as handle:
            json.dump(
                {
                    "written": [os.path.basename(path) for path in figures["written"]],
                    "failed": figures["failed"],
                    "diagnostics": figures["diagnostics"],
                },
                handle, indent=1, default=float,
            )
        if figures["failed"]:
            logger.warning(f"{len(figures['failed'])} figure(s) failed: {sorted(figures['failed'])}")

    return {
        "model": best_model,
        "history": history,
        "results": results,
        "results_dir": results_dir,
        "model_path": final_path,
        "figures": figures,
    }


class NTMVisualizationCallback(keras.callbacks.Callback):
    """Redraw the cheap copy-task figures on a cadence while training runs.

    Epoch 1 (index 0) is always drawn, then every ``frequency`` epochs. The
    expensive end-of-run half (the length sweep, the worst-row grid) is drawn
    once, on the best weights, by :func:`render_final_figures`.

    :param data: Held-out ``TaskData`` the figures are drawn on.
    :param results_dir: The run directory; figures go to ``visualizations/per_epoch``.
    :param frequency: Draw every N epochs.
    :param seed: Seed for the figure row selections.
    """

    def __init__(self, data, results_dir, frequency=5, seed=0):
        super().__init__()
        self.data = data
        self.vis_dir = os.path.join(results_dir, "visualizations", "per_epoch")
        os.makedirs(self.vis_dir, exist_ok=True)
        self.frequency = max(1, int(frequency))
        self.seed = seed

    def on_epoch_end(self, epoch, logs=None):
        """Draw the per-epoch set on the cadence; a failure is logged, never raised."""
        if (epoch + 1) % self.frequency != 0 and epoch != 0:
            return
        window = mask_region(self.data.masks) if self.data.masks is not None else None
        try:
            plot_accuracy_by_position(
                self.model, self.data,
                os.path.join(self.vis_dir, f"epoch_{epoch + 1:03d}_accuracy_by_position.png"),
            )
            plot_copy_predictions(
                self.model, self.data,
                os.path.join(self.vis_dir, f"epoch_{epoch + 1:03d}_copy_predictions.png"),
                n_rows=4, n_worst=0, seed=self.seed,
            )
            plot_addressing_heatmap(
                self.model, self.data.inputs[:1],
                os.path.join(self.vis_dir, f"epoch_{epoch + 1:03d}_addressing.png"),
                n_examples=1, window=window,
            )
        except Exception as exc:  # a per-epoch figure is optional and must not stop training
            logger.warning(f"a per-epoch figure failed at epoch {epoch + 1}: {type(exc).__name__}: {exc}")


def split_task_data(data, validation_split, seed):
    """Deterministically split ``TaskData`` into train and held-out eval parts.

    A seeded permutation partitions row indices into two disjoint, exhaustive
    sets, so the split is reproducible for a given ``seed`` and no row appears
    on both sides. This exists because evaluating on the same ``data`` that was
    fitted (directly or through ``fit``'s ``validation_split``) reports training
    accuracy, not generalization.

    :param data: ``TaskData`` with ``inputs``, ``targets`` and optional ``masks``.
    :param validation_split: Fraction of rows to hold out, in ``[0, 1)``.
    :param seed: Seed for the row permutation.
    :return: ``(train_data, eval_data)``.
    :raises ValueError: If ``validation_split`` is outside ``[0, 1)``.
    """
    if not 0.0 <= validation_split < 1.0:
        raise ValueError(
            f"validation_split must be in [0, 1), got {validation_split!r}"
        )

    num_samples = len(data.inputs)
    if num_samples > 1:
        num_eval = min(max(int(round(num_samples * validation_split)), 0), num_samples - 1)
    else:
        num_eval = 0

    order = np.random.default_rng(seed).permutation(num_samples)
    eval_idx = np.sort(order[:num_eval])
    train_idx = np.sort(order[num_eval:])

    def take(indices):
        return TaskData(
            inputs=data.inputs[indices],
            targets=data.targets[indices],
            masks=None if data.masks is None else data.masks[indices],
            metadata=data.metadata,
        )

    return take(train_idx), take(eval_idx)


def evaluate_model(model, data, num_eval=20, success_threshold=0.9):
    """Detailed evaluation of NTM copy task performance.

    Scores the output phase only: per-sequence exact match and per-bit
    accuracy over the positions the task mask marks as supervised.

    :param model: Object exposing ``predict(inputs, verbose=...)``.
    :param data: ``TaskData`` with ``inputs``, ``targets`` and per-timestep ``masks``.
    :param num_eval: Number of sequences to draw, without replacement. Clamped
        to the number of available rows.
    :param success_threshold: Sequence accuracy above which the task counts as solved.
    :return: Dict with ``bit_accuracy``, ``sequence_accuracy`` and
        ``num_evaluated`` (rows that were not fully masked out).
    """
    num_eval = min(int(num_eval), len(data.inputs))
    if num_eval <= 0:
        logger.warning("evaluate_model: no rows to evaluate.")
        return {
            "bit_accuracy": float("nan"),
            "sequence_accuracy": float("nan"),
            "num_evaluated": 0,
        }

    indices = np.random.choice(len(data.inputs), num_eval, replace=False)
    eval_inputs = data.inputs[indices]
    eval_targets = data.targets[indices]
    eval_masks = data.masks[indices]

    preds = model.predict(eval_inputs, verbose=0)
    preds_binary = (preds > 0.5).astype(float)

    seq_accs = []
    bit_accs = []

    for i in range(num_eval):
        # The mask is per-TIMESTEP, shape (seq_len,), while a prediction is
        # per-ELEMENT, shape (seq_len, output_dim). Broadcast the mask across
        # the output dimension before flattening -- flattening the mask instead
        # only lines up when output_dim == 1.
        mask_boolean = np.broadcast_to(
            eval_masks[i].astype(bool)[:, None], preds_binary[i].shape
        ).ravel()
        p_valid = preds_binary[i].ravel()[mask_boolean]
        t_valid = eval_targets[i].ravel()[mask_boolean]

        if len(p_valid) == 0:
            continue

        seq_accs.append(1.0 if np.array_equal(p_valid, t_valid) else 0.0)
        bit_accs.append(np.mean(p_valid == t_valid))

    mean_bit_acc = float(np.mean(bit_accs)) if bit_accs else float("nan")
    mean_seq_acc = float(np.mean(seq_accs)) if seq_accs else float("nan")

    logger.info(f"Evaluation (N={len(seq_accs)}/{num_eval}): "
                f"Bit Acc={mean_bit_acc:.2%}, Sequence Acc={mean_seq_acc:.2%}")

    if mean_seq_acc > success_threshold:
        logger.info("SUCCESS: NTM has solved the copy task!")
    else:
        logger.info("STATUS: NTM needs more training or tuning.")

    return {
        "bit_accuracy": mean_bit_acc,
        "sequence_accuracy": mean_seq_acc,
        "num_evaluated": len(seq_accs),
    }


if __name__ == '__main__':
    main()
