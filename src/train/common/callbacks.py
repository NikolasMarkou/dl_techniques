"""Common callback and learning rate schedule utilities for training scripts."""

import os
import re
import json
import math
import time
import keras
from datetime import datetime
from typing import Tuple, List, Dict, Optional, Any, Sequence

from dl_techniques.utils.logger import logger
from dl_techniques.utils.model_graph import write_model_graph
from dl_techniques.callbacks.analyzer_callback import EpochAnalyzerCallback
from train.common.config_io import json_numpy_default
from train.common.evaluation import generate_training_curves

# `create_learning_rate_schedule` now lives in dl_techniques.optimization.schedule
# alongside the other LR-schedule construction. It is re-exported here so the
# ~14 existing `from train.common import create_learning_rate_schedule` call
# sites keep working unchanged.
from dl_techniques.optimization.schedule import create_learning_rate_schedule  # noqa: F401


# ---------------------------------------------------------------------

# DECISION plan-2026-08-12T123743-e798a9e1/D-021
# This is the ONE producer of the best-checkpoint path. `create_callbacks`
# below configures `ModelCheckpoint` with `best_checkpoint_path(results_dir)`
# and every reader (currently
# `train.common.nlp.run_finetune_post_training_analysis`) resolves the same
# way, so a writer and a reader CANNOT disagree about the name.
# DO NOT re-spell this literal at a read site. That is exactly how F-23
# happened: a reader hard-coded `best_sentiment_model.keras` while the writer
# here wrote `best_model.keras`, a filename mismatch (on top of a directory
# mismatch) that nothing could detect until a real run crashed at the very end.
# See decisions.md D-021 (which supersedes D-017).
BEST_CHECKPOINT_FILENAME = 'best_model.keras'


def best_checkpoint_path(results_dir: str) -> str:
    """Path `create_callbacks`' `ModelCheckpoint` writes the best model to.

    Args:
        results_dir: A run directory -- the SECOND element of the tuple
            returned by :func:`create_callbacks` (or by
            :func:`train.common.nlp.create_nlp_callbacks`). It is the
            timestamped `results/{prefix}_{model}_{timestamp}` directory, NOT a
            config's static `save_dir`.

    Returns:
        `os.path.join(results_dir, BEST_CHECKPOINT_FILENAME)`.

    Failure mode: none -- this is pure path arithmetic and never touches the
    filesystem, so it returns a path for a checkpoint that may not exist yet
    (e.g. when `fit()` had no validation split and `ModelCheckpoint` never
    fired). Callers that need the file must check for it themselves.
    """
    return os.path.join(results_dir, BEST_CHECKPOINT_FILENAME)


class EpochCSVLogger(keras.callbacks.CSVLogger):
    """``keras.callbacks.CSVLogger`` whose columns are the run's real keys.

    Interface contract (callers: :func:`create_callbacks` and every trainer
    that writes ``training_log.csv`` itself; a census forbids
    ``keras.callbacks.CSVLogger(`` elsewhere under ``src/train``):

    * Arguments ``filename`` and ``separator`` as ``keras.callbacks.CSVLogger``;
      row format as the stock logger. ``append=True`` raises ``ValueError``
      (a rewrite, below, cannot widen a header an earlier run wrote).
    * The header is ``epoch`` plus the sorted keys of the first epoch's logs.
      Keras 3.8 adds ``val_<key>`` for every key when epoch 0 has no ``val_``
      key (meant for ``validation_freq > 1``), so a run without validation
      got a ``val_`` column per metric, every cell ``NA``; this logger does
      not, and a run without validation has no ``val_`` column.
    * When a later epoch brings a key the header lacks (the first validated
      epoch under ``validation_freq > 1``), the file is rewritten once with
      the sorted union as header; every row stays on disk at its epoch end.
      A key an epoch does not log is an empty cell, never ``NA``.
    * ``initial_rows`` (default empty, legacy behaviour) is the resume hook:
      a sequence of ``(epoch, logs)`` pairs from an earlier segment of the same
      run. ``on_train_begin`` still rewrites the file, then writes those rows
      back in order and takes the header from their keys, so the file holds the
      earlier epochs once and the resumed ones after them. ``append=True``
      stays refused. Failure mode: an ``initial_rows`` entry that is not a
      ``(epoch, mapping)`` pair raises at construction.
    """

    def __init__(self, filename, separator=",", append=False, initial_rows=()):
        if append:
            raise ValueError(
                "EpochCSVLogger does not append: a key first seen after "
                "epoch 0 rewrites the file with a wider header, and a rewrite "
                "cannot widen the header an earlier run wrote. Log each run "
                "to its own file.")
        super().__init__(filename, separator=separator, append=False)
        self._initial_rows = [(int(epoch), dict(row)) for epoch, row in initial_rows]
        self._rows = []

    def on_train_begin(self, logs=None):
        self._rows = []
        # Reset keys and writer in case this callback instance is reused
        self.keys = None
        self.writer = None
        super().on_train_begin(logs)
        # DECISION plan-2026-10-30T132432-a865fa08/D-057
        # The earlier segment's rows go back AFTER the stock rewrite, one
        # row per `on_epoch_end` call, so the header-widening path above sees
        # them as ordinary rows. Do NOT open the file in append mode (pinned
        # refusal) and do NOT skip the rewrite: a torn last row of the killed
        # segment would then stay in the file.
        for past_epoch, past_logs in self._initial_rows:
            self.on_epoch_end(past_epoch, past_logs)

    def on_epoch_end(self, epoch, logs=None):
        logs = dict(logs or {})
        if self.keys is None:
            self.keys = sorted(logs)
        elif not set(logs) <= set(self.keys):
            # DECISION plan-2026-10-14T062616-81938e81/D-241
            # Widen the header by rewriting the file from this run's rows.
            # Do NOT pad val_ columns at epoch 0 as the stock logger does: a
            # run without validation then gets a column of NA per metric
            # (D-236). Do NOT buffer rows until the header is known: under
            # validation_freq=N a crash would lose up to N-1 epochs of log.
            self.keys = sorted(set(self.keys) | set(logs))
            self.csv_file.close()
            self.writer = None
            super().on_train_begin()
            for past_epoch, past_logs in self._rows:
                super().on_epoch_end(past_epoch, self._filled(past_logs))
        self._rows.append((epoch, logs))
        super().on_epoch_end(epoch, self._filled(logs))

    def _filled(self, logs):
        """``logs`` over the header's keys, an empty cell for a missing key."""
        return {key: logs.get(key, "") for key in self.keys}


# ---------------------------------------------------------------------
# Monitor-direction resolution
# ---------------------------------------------------------------------

# Metric-name tokens whose direction is DOWN (smaller is better).
#
# Both registries hold only tokens that are UNAMBIGUOUS as metric names,
# because a Keras multi-output monitor key embeds the OUTPUT LAYER's name
# (`val_<output_name>_<metric_name>`). `darkir`'s first output is the
# `layers.Add(name="final_residual")`, so `val_final_residual_psnr` is a real
# monitor key in this repo -- a generic token like `residual`, `score`, `std`
# or `variance` in either set would resolve it off the layer name and get the
# direction exactly backwards. Do not add one.
_MINIMIZE_METRIC_TOKENS = frozenset({
    'loss', 'error', 'err', 'mae', 'mse', 'rmse', 'nrmse', 'mape', 'smape',
    'msle', 'nll', 'nlpd', 'logloss', 'crossentropy', 'perplexity', 'ppl',
    'wer', 'cer', 'fid', 'kid', 'lpips', 'absrel', 'sqrel', 'rmselog',
    'crps', 'pinball', 'divergence', 'kld', 'entropy', 'quantization',
})

# Metric-name tokens whose direction is UP (larger is better).
_MAXIMIZE_METRIC_TOKENS = frozenset({
    'accuracy', 'acc', 'psnr', 'ssim', 'msssim', 'iou', 'miou', 'jaccard',
    'map', 'ap', 'f1', 'fbeta', 'dice', 'auc', 'auroc', 'auprc', 'prauc',
    'precision', 'recall', 'sensitivity', 'specificity', 'r2', 'bleu',
    'rouge', 'meteor', 'cider', 'kappa', 'mcc', 'purity', 'nmi', 'ari',
    'delta1', 'delta2', 'delta3', 'topk', 'top1', 'top3', 'top5',
    'likelihood',
})


# DECISION plan-2026-08-14T233721-d4f9beb2/D-051
# Resolve the selection DIRECTION from a metric-name token registry, never from
# a substring test. DO NOT restore `monitor_mode = 'max' if 'accuracy' in
# monitor else 'min'`: every maximize metric whose name lacks the substring
# "accuracy" -- `val_psnr`, `val_iou`, `val_box_iou`, `val_map`, `val_f1`,
# `val_dice`, `val_auc`, `val_ssim` -- got `mode='min'`, so
# `EarlyStopping(restore_best_weights=True)` RESTORED and `ModelCheckpoint`
# SAVED the WORST epoch. `train_sam3.py` (D-041) measured the cost of exactly
# this class of selection error at box IoU 0.2360 vs an achievable 0.2724.
# DO NOT delegate to Keras' own `mode='auto'` either: it is resolved at
# `on_train_begin`/`on_epoch_end` by looking for a compiled metric OBJECT whose
# `.name` equals the monitor minus its `val_` prefix and reading that object's
# `_direction`, and it RAISES `ValueError` when it cannot find one. Every
# multi-output monitor in this repo (`train_darkir.py`'s
# `f"val_{model.output_names[0]}_psnr"`) is prefixed with the output name and
# therefore matches no metric object -- so `auto` would turn a silently-wrong
# selection into a mid-run crash. Minimize tokens are tested FIRST so a
# composite name like `dice_loss` or `iou_loss` still resolves to `min`.
# See decisions.md D-051.
def resolve_monitor_mode(monitor: str, mode: Optional[str] = None) -> str:
    """Resolve the ``mode`` for a monitored metric from its name.

    Args:
        monitor: The metric key that will be read out of the epoch ``logs``,
            e.g. ``'val_loss'``, ``'val_accuracy'``, ``'val_psnr'``,
            ``'val_output_1_psnr'``. Split into lowercase alphanumeric tokens;
            a leading ``val`` token is dropped.
        mode: Explicit override. ``'min'`` or ``'max'`` is returned unchanged;
            ``None`` (the default) means "infer from ``monitor``".

    Returns:
        ``'min'`` or ``'max'``, suitable for ``keras.callbacks.EarlyStopping``
        and ``keras.callbacks.ModelCheckpoint``.

    Failure mode: raises ``ValueError`` for an explicit ``mode`` that is
    neither ``'min'`` nor ``'max'`` (a typo there would otherwise make Keras
    warn and silently fall back to ``'auto'``). An UNRECOGNIZED metric name
    never raises -- it falls back to ``'min'``, which is what the old
    substring heuristic returned for it, and logs a WARNING naming the metric
    so the caller can pass ``mode=`` explicitly. Add the token to
    ``_MAXIMIZE_METRIC_TOKENS`` / ``_MINIMIZE_METRIC_TOKENS`` rather than
    re-deriving a direction at a call site.
    """
    if mode is not None:
        if mode not in ('min', 'max'):
            raise ValueError(
                f"monitor_mode must be 'min', 'max' or None; got {mode!r}."
            )
        return mode

    tokens = {token for token in re.split(r'[^a-z0-9]+', monitor.lower()) if token}
    tokens.discard('val')

    if tokens & _MINIMIZE_METRIC_TOKENS:
        return 'min'
    if tokens & _MAXIMIZE_METRIC_TOKENS:
        return 'max'

    logger.warning(
        f"Unrecognized monitor metric '{monitor}': its optimization direction "
        f"is not in the token registry, so checkpoint selection falls back to "
        f"mode='min'. If '{monitor}' is a metric to MAXIMIZE, pass "
        f"monitor_mode='max' to create_callbacks (or add its token to "
        f"train.common.callbacks._MAXIMIZE_METRIC_TOKENS)."
    )
    return 'min'


def partial_path(final: str) -> str:
    """Return the name a file is written under before it is moved to ``final``.

    Interface contract: pure. ``final`` must end in an extension (``.keras``); the result is in
    the SAME directory (``os.replace`` is atomic on one filesystem only), ``<stem>.partial<ext>``.

    :param final: the path the finished file must have.
    :return: ``final`` with ``.partial`` inserted before its extension.
    """
    root, extension = os.path.splitext(final)
    return f"{root}.partial{extension}"


def promote_partial(final: str) -> None:
    """Flush ``partial_path(final)`` to disk and move it over ``final`` atomically.

    Interface contract: the caller has written ``partial_path(final)`` completely and closed it.
    A process killed at any instant leaves the earlier ``final`` intact, or the new one whole;
    never a half-written ``final``. Shared by :class:`AtomicModelCheckpoint` (the best model)
    and :func:`train.common.classification_run.finalize_last_epoch` (the final model).

    :param final: the path the finished file must have.
    :raises FileNotFoundError: when the partial file does not exist.
    :raises OSError: when the flush or the rename fails; the partial file is left in place.
    """
    descriptor = os.open(partial_path(final), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(partial_path(final), final)


class AtomicModelCheckpoint(keras.callbacks.ModelCheckpoint):
    """``ModelCheckpoint`` whose file is never seen half written.

    Interface contract: the same arguments as ``keras.callbacks.ModelCheckpoint``
    (``filepath`` must end in ``.keras``; ``save_weights_only=True`` is rejected
    because the ``.partial`` suffix produces a filename Keras 3 refuses). An
    improvement is saved to ``<stem>.partial.keras`` in the SAME directory,
    flushed to disk, and moved over ``filepath`` with ``os.replace``, which is
    atomic on one filesystem. A process killed at any instant therefore leaves
    the earlier best intact or the new one whole. The stock callback writes
    ``filepath`` in place, so a kill mid-write destroys the earlier best as well
    (review-iter-3 concern 3). An epoch that does not improve writes nothing and
    replaces nothing, so a ``.partial.keras`` left by an earlier killed process
    is never promoted.

    ``start_from_epoch`` (default 0, the stock behaviour): an epoch index below
    it saves nothing and does not move ``best``, so the file at ``filepath`` can
    only hold an epoch from it on; a negative value raises ``ValueError``. The
    index is the 0-based absolute epoch Keras passes, also after a resume.

    Failure mode: an ``OSError`` from the save, the flush or the rename propagates
    out of ``fit``, as the stock callback's does. The log line Keras prints for an
    improvement names the ``.partial`` file; the file at ``filepath`` is the result.
    """

    def __init__(self, *args, start_from_epoch: int = 0, **kwargs):
        if kwargs.get("save_weights_only"):
            raise ValueError(
                "AtomicModelCheckpoint does not support save_weights_only=True: "
                "the .partial suffix produces a filename (e.g. model.weights.partial.h5) "
                "that Keras 3 refuses. Use save_weights_only=False (the default) "
                "or a plain ModelCheckpoint instead."
            )
        super().__init__(*args, **kwargs)
        if start_from_epoch < 0:
            raise ValueError(f"start_from_epoch must be >= 0, got {start_from_epoch!r}")
        self.start_from_epoch = int(start_from_epoch)

    def _get_file_path(self, epoch, batch, logs):
        # DECISION plan-2026-10-30T132432-a865fa08/D-069
        # The stock callback is told a TEMPORARY name and the rename happens in
        # `_save_model`. Do NOT hand it `filepath` and "fix" a torn file afterwards: a
        # kill inside `model.save` has already destroyed the earlier best, and a resume
        # then has no best to return to (review-iter-3 concern 3).
        final = super()._get_file_path(epoch, batch, logs)
        self._final_path = final
        return partial_path(final)

    def _save_model(self, epoch, batch, logs):
        # DECISION plan-2026-11-10T095307-d483ffab/D-013
        # An epoch before ``start_from_epoch`` is skipped HERE, before the stock callback compares it
        # with ``best``, so it can never enter ``best``. Do NOT stand in for a window by seeding
        # ``initial_value_threshold`` or lowering ``monitor``: the first epoch inside the window must
        # save whatever it scores, and a seeded threshold could reject it. The window is the epochs
        # the model has trained on the full noise range (decisions.md D-013).
        if epoch < self.start_from_epoch:
            return
        before = self.best
        super()._save_model(epoch, batch, logs)
        if self.save_best_only and self.best == before:
            return
        promote_partial(self._final_path)


def create_callbacks(
        model_name: str,
        results_dir_prefix: str = "model",
        output_root: str = "results",
        run_dir: Optional[str] = None,
        monitor: str = 'val_accuracy',
        monitor_mode: Optional[str] = None,
        patience: int = 15,
        use_lr_schedule: bool = True,
        analyzer_epoch_frequency: int = 1,
        include_tensorboard: bool = False,
        include_terminate_on_nan: bool = False,
        include_analyzer: bool = True,
        analyzer_config: Optional[Any] = None,
        analyzer_start_epoch: int = 1,
        analyzer_on_train_begin: bool = True,
        analyzer_first_epoch: bool = True,
        initial_value_threshold: Optional[float] = None,
        csv_initial_rows: Sequence[Tuple[int, Dict[str, Any]]] = (),
        atomic_best_checkpoint: bool = False,
        selection_start_epoch: int = 0,
        include_model_graph: bool = True,
        model_graph_sample: Any = None,
) -> Tuple[List, str]:
    """
    Create standard training callbacks.

    Parameters
    ----------
    model_name : str
        Name identifier for the model (used in directory naming).
    results_dir_prefix : str
        Prefix for the results directory (e.g., 'convnext_v1', 'convnext_v2').
    output_root : str
        Base directory under which the timestamped run dir is created. Default 'results'.
    run_dir : Optional[str]
        Exact run directory to write artifacts into. When provided, it is used
        verbatim as the results directory and the ``{prefix}_{model_name}_{timestamp}``
        construction (and ``output_root``) is bypassed. Use this when the caller
        already owns a run directory, to avoid creating a second orphan dir.
        Default None preserves the timestamped-dir behavior.
    monitor : str
        Metric to monitor for checkpointing/early stopping.
    monitor_mode : Optional[str]
        Selection direction for `monitor`: 'min', 'max', or None (default) to
        infer it from the metric name via :func:`resolve_monitor_mode`. Pass it
        explicitly for a metric whose name that function does not recognize --
        it logs a WARNING naming the metric and falls back to 'min'.
    patience : int
        Early stopping patience.
    use_lr_schedule : bool
        If True, skip ReduceLROnPlateau (assumes external LR schedule).
    analyzer_epoch_frequency : int
        How often to run the EpochAnalyzerCallback (every N epochs).
    include_tensorboard : bool
        If True, add TensorBoard callback.
    include_terminate_on_nan : bool
        If True, add TerminateOnNaN callback.
    include_analyzer : bool
        If True, add EpochAnalyzerCallback. Set False to disable.
    analyzer_config : Optional[AnalysisConfig]
        Custom AnalysisConfig for EpochAnalyzerCallback. None uses defaults.
    analyzer_start_epoch : int
        Epoch to start running the analyzer (default: 1).
    analyzer_on_train_begin : bool
        Also analyze the untrained model into ``epoch_000`` (default True).
    analyzer_first_epoch : bool
        Also analyze after epoch 1 whatever the cadence says (default True).
        With both on, the schedule is the repository standard: ``epoch_000``,
        ``epoch_001``, then ``analyzer_start_epoch + k * analyzer_epoch_frequency``.
    initial_value_threshold : Optional[float]
        Resume hook, passed to ``ModelCheckpoint``: the best monitored value of
        an earlier segment of the same run, so a worse epoch does not overwrite
        ``best_model.keras``. ``None`` (default) is the legacy behaviour (the
        first epoch always saves).
    csv_initial_rows : Sequence[Tuple[int, Dict[str, Any]]]
        Resume hook, passed to :class:`EpochCSVLogger` as ``initial_rows``: the
        ``(epoch, logs)`` rows of the earlier segment. Empty (default) is the
        legacy behaviour.
    atomic_best_checkpoint : bool
        Use :class:`AtomicModelCheckpoint` for ``best_model.keras``: written to a
        temporary name in the same directory and moved into place, so a kill never
        leaves a torn file. ``False`` (default) is the legacy in-place write.
    include_model_graph : bool
        Attach :class:`ModelGraphCallback`, which writes ``visualizations/model_graph.*`` (the layer
        tree always; the dataflow graph, the picture and the traced SavedModel when they are
        available). ``True`` by default: a run should ship a picture of its own model.
    model_graph_sample : Any
        An input sample for that callback, or ``None`` to take one from the model. A trainer whose
        subclassed model exposes neither ``inputs`` nor a single build shape passes a real batch.
    selection_start_epoch : int
        0-based absolute epoch from which a checkpoint may be saved and ``EarlyStopping`` counts
        (``EarlyStopping(start_from_epoch=...)`` and ``AtomicModelCheckpoint(start_from_epoch=...)``).
        0 (default) is the legacy behaviour. A positive value needs ``atomic_best_checkpoint=True``
        (the stock ``ModelCheckpoint`` has no such argument) and raises ``ValueError`` otherwise;
        a negative value raises ``ValueError``.

    Returns
    -------
    Tuple[List, str]
        List of callbacks and the results directory path.
    """
    if run_dir is not None:
        results_dir = run_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = os.path.join(output_root, f"{results_dir_prefix}_{model_name}_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)

    monitor_mode = resolve_monitor_mode(monitor, monitor_mode)
    if selection_start_epoch < 0:
        raise ValueError(f"selection_start_epoch must be >= 0, got {selection_start_epoch!r}")
    if selection_start_epoch and not atomic_best_checkpoint:
        raise ValueError(
            "selection_start_epoch > 0 needs atomic_best_checkpoint=True: the stock ModelCheckpoint "
            "cannot skip epochs, and an early-stopping window with a checkpoint outside it would "
            "name an epoch that was not saved"
        )
    # DECISION plan-2026-11-10T095307-d483ffab/D-013
    # Both callbacks get the SAME start: a window applied to the stopper alone restores best weights
    # the checkpoint never saved (and the reverse selects a file the stopper never counted). Passed
    # only for the atomic checkpoint, which owns the skip; the stock callback is built exactly as before.
    checkpoint_kwargs = {"start_from_epoch": selection_start_epoch} if atomic_best_checkpoint else {}

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=1,
            mode=monitor_mode,
            start_from_epoch=selection_start_epoch,
        ),
        (AtomicModelCheckpoint if atomic_best_checkpoint else keras.callbacks.ModelCheckpoint)(
            filepath=best_checkpoint_path(results_dir),
            monitor=monitor,
            save_best_only=True,
            verbose=1,
            mode=monitor_mode,
            initial_value_threshold=initial_value_threshold,
            **checkpoint_kwargs,
        ),
        EpochCSVLogger(
            filename=os.path.join(results_dir, 'training_log.csv'),
            initial_rows=csv_initial_rows,
        ),
    ]

    if include_terminate_on_nan:
        callbacks.insert(0, keras.callbacks.TerminateOnNaN())

    if include_analyzer:
        analyzer_kwargs = dict(
            output_dir=os.path.join(results_dir, "epoch_analysis"),
            model_name=model_name,
            epoch_frequency=analyzer_epoch_frequency,
            start_epoch=analyzer_start_epoch,
            analyze_on_train_begin=analyzer_on_train_begin,
            analyze_first_epoch=analyzer_first_epoch,
        )
        if analyzer_config is not None:
            analyzer_kwargs["analysis_config"] = analyzer_config
        callbacks.append(EpochAnalyzerCallback(**analyzer_kwargs))

    if include_tensorboard:
        callbacks.append(keras.callbacks.TensorBoard(
            log_dir=os.path.join(results_dir, "tensorboard"),
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch',
        ))

    # EVERY trainer gets a picture of its own model (see ModelGraphCallback): the layer tree always,
    # the dataflow graph when Keras can trace one. ``analysis_args.figures=False`` turns it off with
    # the rest of the figures.
    if include_model_graph:
        callbacks.append(ModelGraphCallback(
            out_dir=os.path.join(results_dir, "visualizations"),
            sample=model_graph_sample, name=model_name))

    if not use_lr_schedule:
        callbacks.append(
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        )

    logger.info(f"Results will be saved to: {results_dir}")
    return callbacks, results_dir


# ---------------------------------------------------------------------

class ModelGraphCallback(keras.callbacks.Callback):
    """Write the model's graph into the run directory, once before training and again after it.

    Why this is shared rather than per trainer: a subclassed ``keras.Model`` has no graph network, so
    nothing can draw it until ``call`` is traced, and the recipe before this was a per-trainer
    ``try``/``except`` around ``keras.utils.plot_model`` that logged a warning: a run shipped no
    picture of its own model and nobody was told. ``create_callbacks`` attaches this for every
    trainer, so every run now writes, into ``<run>/visualizations/``:

    - ``model_graph.md``: the layer tree as a Mermaid block (GitHub and VS Code render it with
      nothing installed) and the same layers as a table;
    - ``model_graph.dot``: graphviz source for ``dot -Tpng``;
    - ``model_graph.keras``: the DATAFLOW graph, a functional twin of the model's own layers, which
      a graph viewer reads as a layer graph (that is the file that fixes a subclassed model showing
      up as one opaque block);
    - ``model_graph.png``/``.svg`` when ``pydot`` and the graphviz ``dot`` binary are installed, and
      ``saved_model/`` (the traced TensorFlow graph, the op-level view) when the model holds no
      resource that TensorFlow refuses to export;
    - ``model_graph.json``: what was written, what was not, and why, so a missing picture is visible
      instead of silent.

    The first pass (``on_train_begin``) draws the layer tree alone: a model that has not been called
    yet cannot be traced, and a killed run still ships a diagram. The full pass (``on_train_end``)
    draws everything, by which point the model has certainly been built and called.

    Nothing here fails a run: :func:`~dl_techniques.utils.model_graph.write_model_graph` records each
    artifact it could not write and this callback logs the count and the keys.

    Args:
        out_dir: Directory for the artifacts (a trainer passes its run's ``visualizations/``).
        sample: An input sample, or ``None`` to take one from the model itself. A trainer whose
            subclassed model exposes neither ``inputs`` nor a single build shape passes a real batch
            of its data here, and then gets the dataflow graph too.
        name: The graph's title (a trainer passes the run's model name).
    """

    def __init__(self, out_dir: str, sample: Any = None, name: str = "model") -> None:
        super().__init__()
        self.out_dir = out_dir
        self.sample = sample
        self.name = name
        self.result: Optional[Dict[str, Any]] = None

    def _write(self, full: bool) -> None:
        """Write the artifacts; ``full`` also asks for the picture and the traced SavedModel."""
        result = write_model_graph(self.model, self.out_dir, self.sample, name=self.name,
                                   graphviz=full, saved_model=full)
        self.result = result
        payload = {key: result[key] for key in ("written", "failed", "traced", "layers", "params")}
        with open(os.path.join(self.out_dir, "model_graph.json"), "w") as handle:
            json.dump(payload, handle, indent=1)
        if result["failed"]:
            logger.info(f"model graph: {len(result['written'])} artifact(s) written, "
                        f"{len(result['failed'])} not ({sorted(result['failed'])})")

    def on_train_begin(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Write the layer tree before the first epoch (a killed run keeps it)."""
        self._write(full=False)

    def on_train_end(self, logs: Optional[Dict[str, Any]] = None) -> None:
        """Write everything, now that the model has been built and called for real."""
        self._write(full=True)


# NOT @register_dl_technique: callbacks are never
# serialized as part of a model (StepCheckpointCallback precedent, SYSTEM.md).
class EpochMetricsPlotCallback(keras.callbacks.Callback):
    """Accumulate per-epoch metrics and emit mid-training curve PNGs.

    Replaces the three near-identical hand-rolled per-epoch matplotlib
    metrics callbacks previously local to ``resnet``, ``vit``, and ``bfunet``
    (plan_2026-06-02_35651564, F10). Accumulates ``loss`` plus each requested
    metric (and its ``val_`` counterpart) across epochs, then on a fixed
    cadence delegates plotting to
    :func:`train.common.evaluation.generate_training_curves` so no raw
    matplotlib lives in ``common``.

    The plot guard is fail-soft-but-LOUD: a plotting failure is logged at
    WARNING with a traceback and never aborts the (multi-hour) training run.

    Args:
        viz_dir: Directory the per-epoch PNGs (and optional JSON) are written
            into. Created with ``exist_ok=True`` at construction time.
        metric_names: Metric keys (besides ``loss``) to accumulate and plot,
            e.g. ``["accuracy", "top5_accuracy"]``. Each entry's ``val_``
            counterpart is also tracked when present in the epoch logs.
        every_n: Plot cadence. A plot is produced when
            ``(epoch + 1) % every_n == 0`` or on the first epoch
            (``epoch == 0``). Defaults to ``5``.
        write_json: If ``True``, also dump the latest accumulated metrics to
            ``viz_dir/latest_metrics.json`` (serialized via
            :func:`train.common.config_io.json_numpy_default`). Defaults to
            ``False``.
    """

    def __init__(
            self,
            viz_dir: str,
            metric_names: List[str],
            every_n: int = 5,
            write_json: bool = False,
    ) -> None:
        super().__init__()
        # LESSON: makedirs at the top of every save-capable component.
        os.makedirs(viz_dir, exist_ok=True)

        self.viz_dir = viz_dir
        self.metric_names = list(metric_names)
        self.every_n = every_n
        self.write_json = write_json

        # Accumulators: 'loss' + each metric, plus their 'val_' counterparts.
        # val_ keys are appended only when present in a given epoch's logs.
        self.train_metrics: Dict[str, List[float]] = {
            "loss": [],
            **{name: [] for name in self.metric_names},
        }
        self.val_metrics: Dict[str, List[float]] = {
            "val_loss": [],
            **{f"val_{name}": [] for name in self.metric_names},
        }

    def on_epoch_end(
            self, epoch: int, logs: Optional[Dict[str, Any]] = None
    ) -> None:
        """Bucket float-coercible logs, then plot on the configured cadence."""
        if logs is None:
            logs = {}

        for metric_name, metric_value in logs.items():
            try:
                val = float(metric_value)
            except (ValueError, TypeError):
                continue
            if metric_name in self.train_metrics:
                self.train_metrics[metric_name].append(val)
            elif metric_name in self.val_metrics:
                self.val_metrics[metric_name].append(val)

        if (epoch + 1) % self.every_n == 0 or epoch == 0:
            self._plot(epoch)

    def _build_history(self) -> Dict[str, List[float]]:
        """Assemble the dict ``generate_training_curves`` consumes.

        Drops empty accumulators so a never-populated ``val_`` key does not
        produce a zero-length series.
        """
        history: Dict[str, List[float]] = {}
        for key, values in self.train_metrics.items():
            if values:
                history[key] = values
        for key, values in self.val_metrics.items():
            if values:
                history[key] = values
        return history

    def _plot(self, epoch: int) -> None:
        """Delegate per-epoch curve plotting; fail-soft-but-loud."""
        # LESSON: makedirs again at save time (dir may have been removed).
        os.makedirs(self.viz_dir, exist_ok=True)
        try:
            history = self._build_history()
            if not history.get("loss"):
                return

            generate_training_curves(
                history,
                self.viz_dir,
                filename=f"epoch_{epoch + 1:03d}_metrics",
            )

            if self.write_json:
                metrics_data = {
                    "epoch": epoch + 1,
                    "train_metrics": self.train_metrics,
                    "val_metrics": self.val_metrics,
                }
                json_path = os.path.join(self.viz_dir, "latest_metrics.json")
                with open(json_path, "w") as f:
                    json.dump(
                        metrics_data, f, indent=2, default=json_numpy_default
                    )
        except Exception as e:
            logger.warning(
                f"EpochMetricsPlotCallback: failed to create metrics plots: {e}",
                exc_info=True,
            )


# ---------------------------------------------------------------------

def read_current_lr(model: keras.Model) -> float:
    """Read the current learning rate from ``model``'s live optimizer.

    ``optimizer.learning_rate`` already returns the CURRENT VALUE -- Keras
    evaluates an attached ``LearningRateSchedule`` at the optimizer's step
    before handing it back -- so a plain ``float()`` of it tracks the schedule
    correctly. The isinstance branch below is defensive, for the case where an
    optimizer hands back the schedule object itself.

    Returns ``float('nan')`` if the optimizer or its learning rate is
    unavailable (e.g. called before ``compile``), so a logging path can never
    abort training.
    """
    try:
        optimizer = model.optimizer
        lr = optimizer.learning_rate
        if isinstance(lr, keras.optimizers.schedules.LearningRateSchedule):
            return float(keras.ops.convert_to_numpy(lr(optimizer.iterations)))
        return float(keras.ops.convert_to_numpy(lr))
    except Exception:
        return float("nan")


# NOT @register_dl_technique: callbacks are never serialized with a model.
class BestSubmodelCheckpoint(keras.callbacks.Callback):
    """Save one sub-model of the fitted model whenever the monitor improves.

    Interface contract (callers: ``train.clip.train_clip`` (``clip_model`` of
    the contrastive wrapper), ``train.lightglue.train_lightglue``
    (``lightglue``), ``train.superpoint.train_superpoint`` (``superpoint``)):

    * The stock ``ModelCheckpoint`` writes ``self.model``, the training
      scaffold (a wrapper with a loss, a frozen front end, stacked outputs),
      which is not the reusable artefact and may not deserialize. This writes
      ``getattr(self.model, attribute)`` to ``filepath`` instead.
    * An epoch whose ``logs[monitor]`` is a finite improvement (strict, in
      ``mode``) saves; a missing or NaN value logs a warning and saves
      nothing. ``best`` and ``best_epoch`` (0-based) hold the last save.
    * ``mode`` ``None`` resolves from the key with
      :func:`resolve_monitor_mode`.

    :param filepath: ``.keras`` path (use ``best_checkpoint_path(run_dir)``).
    :param attribute: Name of the sub-model attribute on the fitted model.
    :param monitor: Log key, e.g. ``"val_loss"``.
    :param mode: ``"min"``, ``"max"`` or ``None``.
    """

    def __init__(self, filepath: str, attribute: str, monitor: str = "val_loss",
                 mode: Optional[str] = None) -> None:
        super().__init__()
        self.filepath = filepath
        self.attribute = attribute
        self.monitor = monitor
        self.mode = resolve_monitor_mode(monitor, mode)
        self.best: Optional[float] = None
        self.best_epoch: Optional[int] = None

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        return value < self.best if self.mode == "min" else value > self.best

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        value = (logs or {}).get(self.monitor)
        if value is None or not math.isfinite(float(value)):
            logger.warning(
                f"BestSubmodelCheckpoint: {self.monitor!r} missing or not finite "
                f"at epoch {epoch}")
            return
        value = float(value)
        if self._improved(value):
            self.best, self.best_epoch = value, epoch
            getattr(self.model, self.attribute).save(self.filepath)
            logger.info(
                f"Epoch {epoch + 1}: {self.monitor} improved to {value:.6g}, saved "
                f"{self.attribute} to {self.filepath}")


# NOT @register_dl_technique: callbacks are never
# serialized as part of a model (StepCheckpointCallback precedent, SYSTEM.md).
class LearningRateLogger(keras.callbacks.Callback):
    """Record the current learning rate into ``logs`` each epoch.

    Consolidates the copies that lived in the power_mlp and capsnet trainers
    (a third, in ``clip/train_clip.py``, was never instantiated and was
    deleted). Their bodies were equivalent; this is a de-duplication, NOT a
    behaviour change -- see :func:`read_current_lr` on why the plain
    ``float(optimizer.learning_rate)`` they used was already correct.

    Callback ordering: Keras runs callbacks in list order and CSVLogger writes
    the row from ``logs`` at ITS position, so this logger must be inserted at
    the FRONT of the list (index 0) for ``lr`` to reach ``training_log.csv``.
    On a non-finite read it writes ``nan`` into ``logs`` (the CSV cell reads
    ``nan``); :class:`EpochLogLine` then leaves the rate out of the printed line.

    By default the rate is read in ``on_epoch_end``. With a per-step schedule
    that is the rate of the NEXT epoch's first step, not the rate the epoch
    trained at (the last epoch shows the schedule's value one step past its
    end). ``at_epoch_start=True`` reads it in ``on_epoch_begin`` instead and
    writes that value into ``logs`` at ``on_epoch_end``, so the recorded rate
    is the one the epoch's first step used. The default is unchanged: existing
    adopters (power_mlp, capsnet) keep their recorded history byte for byte.

    Args:
        log_key: Key written into ``logs``. The default ``'lr'`` matches what
            the adopting trainers already recorded in their history; changing
            it renames the series in every downstream plot and CSV column.
        at_epoch_start: When ``True``, record the rate at the START of the
            epoch (see above). Default ``False``: record it at the end.
    """

    def __init__(self, log_key: str = "lr", at_epoch_start: bool = False) -> None:
        super().__init__()
        self.log_key = log_key
        self.at_epoch_start = at_epoch_start
        self._epoch_start_lr = float("nan")

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if self.at_epoch_start:
            self._epoch_start_lr = read_current_lr(self.model)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if logs is None:
            logs = {}
        logs[self.log_key] = (
            self._epoch_start_lr if self.at_epoch_start else read_current_lr(self.model)
        )


# DECISION plan-2026-09-19T131351-b8d39688/D-007: the per-epoch line is built from the TRUE
# epoch ``logs`` and written through the repo logger (console and run.log). Do NOT treat
# the Keras progress bar as the reference and do NOT copy its train numbers into this line:
# the bar averages the already-running-mean logs a second time
# (keras/src/utils/progbar.py:84-100, no ``stateful_metrics``), so its train metrics read
# low, most in a fast-learning first epoch. Val numbers agree with the bar. This class is
# the promoted body of the ConvNeXt trainer's ``_EpochLogLine`` (D-019 there); the second
# call site (bfunet) is what earned the promotion, so do NOT copy it back into a trainer.
# NOT @register_dl_technique: callbacks are never serialized as part of a model.
class EpochLogLine(keras.callbacks.Callback):
    """Log one ``Epoch N/E - loss X - ... - lr X - time Ns`` line per epoch.

    Interface contract:
        ``EpochLogLine(keys)`` -- ``keys`` is the ordered tuple of ``logs`` keys to
        print with 4 decimals (required, no default: the metric set is the trainer's
        decision). A key absent from ``logs`` (a metric the model does not compile,
        validation metrics after a failed evaluation) is skipped, never printed as a
        placeholder. ``logs['lr']`` is appended as ``lr X`` (``.6g``) only when it is
        present and finite. The elapsed time is measured here, ``on_epoch_begin`` to
        ``on_epoch_end`` of THIS callback, so callbacks placed after it (a dashboard
        redraw) stay outside its clock; the per-epoch values are kept and read back through
        the ``epoch_times`` property (a copy, epoch 1 first) for a run summary. Nothing else
        is returned and ``logs`` is never modified; a failure to format cannot be swallowed,
        so keep ``keys`` to numeric entries.

    Reads the epoch ``logs`` exactly as CSVLogger does, so the line equals the CSV row
    (to the printed precision). Place it AFTER ``LearningRateLogger`` (which writes
    ``logs['lr']``) and after every callback that changes ``logs``.

    Args:
        keys: Ordered ``logs`` keys to print.
    """

    def __init__(self, keys: Tuple[str, ...]) -> None:
        super().__init__()
        self.keys = tuple(keys)
        self._epoch_start = 0.0
        self._epoch_times: List[float] = []

    @property
    def epoch_times(self) -> List[float]:
        """Seconds of every epoch so far, in order, as printed on the epoch line (a copy)."""
        return list(self._epoch_times)

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        self._epoch_start = time.perf_counter()

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs or {}
        elapsed = time.perf_counter() - self._epoch_start
        self._epoch_times.append(elapsed)
        total = (self.params or {}).get("epochs", "?")
        parts = [f"Epoch {epoch + 1}/{total}"]
        parts += [f"{key} {float(logs[key]):.4f}" for key in self.keys if key in logs]
        lr = logs.get("lr")
        if lr is not None and math.isfinite(float(lr)):
            parts.append(f"lr {float(lr):.6g}")
        parts.append(f"time {elapsed:.1f}s")
        logger.info(" - ".join(parts))
