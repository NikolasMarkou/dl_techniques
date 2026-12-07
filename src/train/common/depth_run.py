"""The scoring of the ``depth_estimation`` task: loss, metrics, the two constant baselines, per-crop Pearson and the
held-out report.

The loss and the metrics are the legacy trainer's (written here since plan 0cf2bb0d, Step 2; the trainer ``train.depth_anything`` that imported
them back was deleted in Step 11): Depth Anything
V1's masked affine-invariant loss and five depth metrics aligned per image by scale and shift, each reading the
WHOLE target ``y = [disparity, mask]``. The constant and layout baselines are the ``val_loss`` of a weightless
:class:`train.common.pretrain_run.ConstantPredictor` evaluated under that compiled loss, so a baseline and
``val_loss`` share one reduction. A constant prediction scores exactly 1.0 under the masked loss (its normalized
map is 0, and the target's mean absolute normalized value is 1 by construction).

The held-out report scores the TEST crops once, from per-crop values: the model's loss and Pearson, the constant,
the layout and its Pearson, and the paired model-minus-layout difference with its standard error. Selection crops
select and are never reported as held-out.

Interface contract
------------------
``loss_and_metrics() -> (loss, metrics)``
    A fresh ``AffineInvariantLoss(masked=True)`` and the five metrics ``abs_rel``, ``sq_rel``, ``rmse``,
    ``rmse_log``, ``delta_1.25`` (on the normalized-disparity scale, not the paper's metric depth).
``constant_baseline(ds) -> float`` and ``layout_baseline(layout, ds) -> float``
    :param ds: one finite pass of ``(rgb, y)`` batches (``DepthBatches.select_ds`` or ``test_ds``).
    :param layout: the ``(S, S, 1)`` average layout map.
    :return: ``model.evaluate`` of the zero map, or of the layout map, under the compiled loss.
``selection_baselines(data) -> {"constant", "layout"}``
    Both baselines on ``data.select_ds``: the two terms of the bar besides the epoch-zero ``val_loss``.
``per_crop_loss(y, pred) -> (n,) float64`` and ``per_crop_pearson(y, pred) -> (n,) float64``
    :param y: ``(n, S, S, 2)`` targets; :param pred: ``(n, S, S, 1)`` predictions (a broadcast view is fine).
    Pearson is over the valid pixels of each crop, ``nan`` where the prediction or the disparity is constant there.
``held_out_report(model, data) -> dict``
    Plain floats and ints: ``n``; ``loss``, ``pearson``, ``layout``, ``layout_pearson``, ``model_minus_layout``,
    each a mean over the test crops with its ``*_sem`` (sample standard deviation over the square root of the
    count); ``pearson_n`` and ``layout_pearson_n`` (crops with a finite coefficient); ``constant``.
``build_depth_loss() -> keras.losses.Loss`` and ``build_depth_metrics() -> [keras.metrics.Metric]``
    The functions behind ``loss_and_metrics`` (same objects, fresh each call): ``AffineInvariantLoss(masked=True)`` and the five
    scale-and-shift-aligned metrics ``abs_rel``, ``sq_rel``, ``rmse``, ``rmse_log``, ``delta_1.25``. Each takes the two-channel
    ``y_true = concat([disparity, mask], -1)``. Moved here from ``train.depth_anything.train_depth_anything`` (deleted, plan 0cf2bb0d).
``decoder_lr_multipliers(model, pretrained_start) -> {variable path: multiplier}``
    :param model: the built ``DepthAnything``. :param pretrained_start: whether the encoder starts from trained weights.
    :return: from a pretrained start every trainable variable of ``model.decoder`` -> :data:`DECODER_LR_MULTIPLIER`; from a random
        start ``{}`` (a stock optimizer). Reads variable paths only; never raises for a built model.
``prediction_grid(data, vis_dir) -> DepthPredictionGridCallback``
    The per-epoch figure: rgb, target and aligned prediction of :data:`GRID_CROPS` selection crops spread evenly over
    the set (crop ``i * n_select // GRID_CROPS``), every
    :data:`MONITOR_EVERY_N_EPOCHS` epochs (the legacy trainer's cadence), written under ``vis_dir``; row 1 shows the
    crops un-standardized (the inverse of ``standardize_imagenet``).

This module imports Keras and TensorFlow; ``train.api`` imports it inside functions only.
"""

import math
from typing import Any, Dict, List, Sequence, Tuple

import keras
import numpy as np

from train.common.pretrain_run import ConstantPredictor
from train.common.stats import mean_std
from dl_techniques.losses.affine_invariant_loss import AffineInvariantLoss
from dl_techniques.metrics.depth_metrics import (
    align_scale_and_shift,
    AbsRelMetric,
    DeltaThresholdMetric,
    RMSELogMetric,
    RMSEMetric,
    SqRelMetric,
)

# ---------------------------------------------------------------------

#: Crops per call of the loss in :func:`per_crop_loss`.
LOSS_CHUNK = 32
#: Selection crops the per-epoch prediction grid draws.
GRID_CROPS = 8
#: "the randomly initialized decoder uses a 10x larger learning rate" (arXiv
#: 2401.10891, section 4.1): the decoder's multiplier from a pretrained start.
DECODER_LR_MULTIPLIER = 10.0
#: Epochs between two prediction grids: the value of ``DepthAnythingTrainingConfig.monitor_every_n_epochs`` of the legacy trainer
#: (which now reads it from here), so the task's grid draws at the cadence the legacy trainer did.
MONITOR_EVERY_N_EPOCHS = 5

# ---------------------------------------------------------------------
# LOSS, METRICS AND THE DECODER'S LEARNING-RATE TABLE (moved verbatim from ``train.depth_anything.train_depth_anything``, deleted by plan 0cf2bb0d)
# ---------------------------------------------------------------------


def build_depth_loss() -> keras.losses.Loss:
    """The loss the trainer compiles: Depth Anything V1's affine-invariant MAE.

    Interface contract: returns a fresh ``AffineInvariantLoss(masked=True)``.
    It takes ``y_true = concat([disparity, mask], -1)`` from
    ``MegaDepthDataset`` and the model's ``(B, H, W, 1)`` output; per map, the
    prediction and the target are each shifted by their median and divided by
    their mean absolute deviation over the valid pixels, and the loss is the
    mean absolute difference there (arXiv 2401.10891, eq. 1-3). It is invariant
    to a positive scale and any shift of the prediction.

    :return: The loss for ``model.compile``.
    """
    # DECISION plan-2026-10-14T062616-81938e81/D-108
    # Do NOT go back to an L1 on the raw prediction against a fixed-range
    # target: DepthAnything's output is ReLU'd (D-031), so a [-1, 1] target
    # had a half no prediction could reach. The reference loss compares the
    # median/MAD-normalized maps, which a non-negative output can match.
    return AffineInvariantLoss(masked=True)


def _scale_shift_aligned(metric_cls):
    """A subclass of a ``depth_metrics`` metric that scores the aligned prediction.

    The prediction is first aligned to the target by per-image least squares
    (``align_scale_and_shift``), since the affine-invariant loss leaves its
    scale and shift free. The shared metrics take values in ``[-1, 1]`` and
    shift them to ``[0, 1]`` themselves, so the ``[0, 1]`` target and the
    aligned prediction are handed over as ``2 x - 1``.
    """

    class Aligned(metric_cls):
        def update_state(self, y_true_and_mask, y_pred, sample_weight=None):
            target = y_true_and_mask[..., :1]
            mask = y_true_and_mask[..., 1:]
            aligned = align_scale_and_shift(y_pred, target, mask)
            super().update_state(
                keras.ops.concatenate([target * 2.0 - 1.0, mask], axis=-1),
                aligned * 2.0 - 1.0,
                sample_weight,
            )

    Aligned.__name__ = Aligned.__qualname__ = f"ScaleShiftAligned{metric_cls.__name__}"
    return Aligned


def build_depth_metrics() -> List[keras.metrics.Metric]:
    """The five depth metrics the trainer compiles, under their history keys.

    Interface contract: returns fresh metric objects named ``abs_rel``,
    ``sq_rel``, ``rmse``, ``rmse_log`` and ``delta_1.25``. Each takes the
    two-channel ``y_true = concat([disparity, mask], -1)`` that
    ``MegaDepthDataset`` yields, masks invalid pixels itself, and scores the
    prediction after per-image least-squares scale-and-shift alignment to the
    target, so the values are on the ``[0, 1]`` normalized-disparity scale (not
    metric depth, and not comparable with the paper's depth-space numbers).

    :return: The metric list for ``model.compile``.
    """
    # DECISION plan-2026-10-14T062616-81938e81/D-100
    # Do NOT slice the mask channel off before these metrics (the old
    # `_DepthOnlyMetricWrapper`): they read the mask from `y_true[..., 1:]`, so
    # a depth-only `y_true` leaves no valid pixel and every metric reads 0.0.
    return [
        _scale_shift_aligned(AbsRelMetric)(name="abs_rel"),
        _scale_shift_aligned(SqRelMetric)(name="sq_rel"),
        _scale_shift_aligned(RMSEMetric)(name="rmse"),
        _scale_shift_aligned(RMSELogMetric)(name="rmse_log"),
        _scale_shift_aligned(DeltaThresholdMetric)(threshold=1.25, name="delta_1.25"),
    ]


def decoder_lr_multipliers(model: "keras.Model", pretrained_start: bool) -> Dict[str, float]:
    """The optimizer's per-variable learning-rate table.

    Interface contract (caller: the ``depth_estimation`` task's ``optimizer_options``; the legacy ``train_depth_anything`` was the other until plan 0cf2bb0d deleted it): from a
    pretrained start, every trainable variable of ``model.decoder`` (the DPT
    head) by path -> :data:`DECODER_LR_MULTIPLIER`; from a random start an
    empty table (every variable at the base rate, a stock ``AdamW``). Reads
    variable paths only; never raises for a built model.

    :param model: The built ``DepthAnything`` (anything with ``.decoder.trainable_variables``).
    :param pretrained_start: whether the encoder starts from trained weights.
    :return: ``{variable path: multiplier}`` for ``optimizer_builder``.
    """
    # DECISION plan-2026-10-14T062616-81938e81/D-138
    # Do NOT give a random start the 10x head: the paper's 10x is for a
    # randomly initialized decoder on a PRETRAINED encoder, and every
    # from-scratch measurement here (D-115, D-132) trained one rate.
    if not pretrained_start:
        return {}
    return {v.path: DECODER_LR_MULTIPLIER for v in model.decoder.trainable_variables}

# ---------------------------------------------------------------------

# ---------------------------------------------------------------------


def loss_and_metrics() -> Tuple["keras.losses.Loss", List["keras.metrics.Metric"]]:
    """The compiled loss and metrics of a depth run, fresh objects each call; see the module contract."""
    return build_depth_loss(), build_depth_metrics()


def _map_shape(ds: Any) -> Tuple[int, ...]:
    """``(S, S, 1)``: the prediction shape of the crops of ``ds``."""
    return tuple(int(n) for n in ds.element_spec[1].shape[1:-1]) + (1,)


def _evaluate_constant(value: np.ndarray, ds: Any) -> float:
    """``val_loss`` of a model that outputs ``value`` for every crop, under the compiled masked loss."""
    model = ConstantPredictor(value, _map_shape(ds))
    model.compile(optimizer="sgd", loss=build_depth_loss(), jit_compile=False)
    return float(model.evaluate(ds, verbose=0, return_dict=True)["loss"])


def constant_baseline(ds: Any) -> float:
    """The zero map's loss on one pass of ``ds``; see the module contract."""
    # DECISION plan-2026-11-17T110935-9c7b9096/D-006: the constant term of the bar is MEASURED through the
    # compiled loss, never typed as 1.0. Do NOT replace it with the closed-form value or a numpy copy of the
    # loss: the bar must compare val_loss with a number made by the same reduction (a typed 1.0 would also
    # hide a change of the loss or of the mask channel that moves every val_loss).
    return _evaluate_constant(np.zeros(_map_shape(ds), np.float32), ds)


def layout_baseline(layout: np.ndarray, ds: Any) -> float:
    """The layout map's loss on one pass of ``ds``; see the module contract."""
    return _evaluate_constant(np.asarray(layout, np.float32), ds)


def selection_baselines(data: Any) -> Dict[str, float]:
    """The constant and the layout baselines on the SELECTION crops; see the module contract."""
    return {"constant": constant_baseline(data.select_ds), "layout": layout_baseline(data.layout, data.select_ds)}


def per_crop_loss(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """The masked loss of each crop (``AffineInvariantLoss.call`` keeps the batch axis), as float64."""
    loss = build_depth_loss()
    out = []
    for lo in range(0, len(y), LOSS_CHUNK):
        values = loss.call(keras.ops.convert_to_tensor(np.asarray(y[lo:lo + LOSS_CHUNK], np.float32)),
                           keras.ops.convert_to_tensor(np.asarray(pred[lo:lo + LOSS_CHUNK], np.float32)))
        out.append(keras.ops.convert_to_numpy(values))
    return np.concatenate(out).astype(np.float64).reshape(-1)


def per_crop_pearson(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Pearson of prediction and disparity over the valid pixels of each crop, float64; see the module contract."""
    out = np.full(len(y), np.nan, np.float64)
    for i in range(len(y)):
        valid = y[i, ..., 1] > 0
        a = np.asarray(pred[i, ..., 0], np.float64)[valid]
        b = np.asarray(y[i, ..., 0], np.float64)[valid]
        if a.size == 0 or np.ptp(a) == 0 or np.ptp(b) == 0:
            continue
        a, b = a - a.mean(), b - b.mean()
        out[i] = float(np.dot(a, b) / math.sqrt(np.dot(a, a) * np.dot(b, b)))
    return out


def _mean_and_sem(values: Sequence[float]) -> Tuple[float, float, int]:
    """Mean, standard error and count of the finite values."""
    values = np.asarray(values, np.float64)
    n = int(np.isfinite(values).sum())
    mean, std = mean_std(values, ddof=1)
    return mean, (std / math.sqrt(n) if n else float("nan")), n


def held_out_report(model: "keras.Model", data: Any) -> Dict[str, Any]:
    """The test block, scored once on ``data.test_ds`` in order; see the module contract."""
    y = data.y_test
    pred = model.predict(data.test_ds, verbose=0)
    if pred.shape != y.shape[:-1] + (1,):
        raise ValueError(f"the model predicted {pred.shape} for {y.shape[0]} test crops of {y.shape[1:-1]}")
    layout = np.broadcast_to(data.layout, pred.shape)
    loss, layout_loss = per_crop_loss(y, pred), per_crop_loss(y, layout)
    report: Dict[str, Any] = {"n": int(len(y))}
    for key, values in (("loss", loss), ("pearson", per_crop_pearson(y, pred)), ("layout", layout_loss),
                        ("layout_pearson", per_crop_pearson(y, layout)), ("model_minus_layout", loss - layout_loss)):
        mean, sem, n = _mean_and_sem(values)
        report[key], report[f"{key}_sem"] = mean, sem
        if key.endswith("pearson"):
            report[f"{key}_n"] = n
    report["constant"] = constant_baseline(data.test_ds)
    return report


def prediction_grid(data: Any, vis_dir: Any) -> Any:
    """The per-epoch prediction grid of selection crops spread over the set; see the module contract."""
    from dl_techniques.callbacks.depth_visualization import DepthPredictionGridCallback
    from dl_techniques.datasets.vision.imagenet2012 import IMAGENET_MEAN, IMAGENET_STD

    n = min(GRID_CROPS, int(data.n_select))
    # The crops are in scene order (about 13 a scene at the defaults): crop i * n_select // n, not n of one scene.
    picked = np.arange(n) * int(data.n_select) // n
    x, y = data.x_select[picked], data.y_select[picked]
    # Row 1 is drawn in the [-1, 1] convention; the crops are ImageNet-standardized, so the inverse of
    # `standardize_imagenet` gives the picture back.
    display = (x * np.asarray(IMAGENET_STD, np.float32) + np.asarray(IMAGENET_MEAN, np.float32)) * 2.0 - 1.0
    return DepthPredictionGridCallback(
        val_rgb=x, val_depth=y[..., :1], val_mask=y[..., 1:], output_dir=vis_dir,
        frequency=MONITOR_EVERY_N_EPOCHS, max_samples=n,
        title="Depth Anything, selection crops", display_rgb=display.astype(np.float32))
