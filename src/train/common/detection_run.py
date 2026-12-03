"""What an ``object_detection`` run needs beside stock ``fit``: the mAP instrument, a defined epoch zero, two baselines, a callback and the loss.

``YOLOv12MultiTask`` has only ``call`` and the library loss; the run is stock ``compile`` and ``fit`` plus a callback that writes the COCO AP50 of the
selection split into the epoch logs (the monitor ``val_map50`` the checkpoint, the stopper and the CSV all read). Nothing here is a ``train_step``.
The instrument decodes with the library decode (``dl_techniques.utils.yolo_decode``, the one decode of the instrument, ``predict`` and the export
check), maps boxes back to each image's original size by the inverse of the one stretch resize and scores with pycocotools against a ground truth
built by the SAME reader that built the training labels (``train.common.detection_data``).

The module imports TensorFlow and Keras, so it cannot live in ``train.api``, which imports it inside functions only. Like ``forecast_run`` it imports
``train.api`` (the constants of the detector's geometry: one definition).

Interface contract
------------------
``Reading(ap50, ap5095, per_class)``
    One COCO reading. ``per_class`` maps a COCO category id to its AP50 (``NaN`` for a class with no non-crowd ground truth in the evaluated images, which
    the mean and the class floor leave out). A failed reading is ``Reading(NaN, NaN, {})``.

``ground_truth_of(data, split="select") -> GroundTruth``
    :param data: a ``train.common.detection_data.DetectionBatches``. :param split: ``"select"`` or ``"test"``.
    :return: the split's pycocotools ground truth, its image ids in STREAM order (the instrument reads ids by position from an unshuffled stream), the sizes
        and the anchors of the detector at the training size.

``map_of(model, ds, gt, forward=None) -> Reading``
    :param ds: the split's finite, unshuffled stream, whole pass, a ragged last batch kept; batches are ``(images, labels)`` or images. :param forward: a
        ``forward(images) -> (batch, anchors, 4 * reg_max + classes)`` callable; ``None`` is :func:`compiled_forward` of ``model``.
    :return: the :class:`Reading`. A model that emits nothing above the score floor scores ``0.0`` (a true zero, never NaN); a non-finite model output and a
        scoring exception score NaN with the cause logged (the sequence ends such a run as diverged, by design).
    :raises NoGroundTruth: the images carry no non-crowd annotation (refused BEFORE the model runs). :raises ValueError: the stream gave another number of
        images than the ground truth has (the order contract is broken).

``compiled_forward(model, training=False)``
    A graph-compiled call of the model, one trace for every batch size. An eager call of a YOLOv12 model costs seconds per batch (every grouped
    convolution retraces), the compiled one a few hundredths (D-035).

``calibrated_clone(model, data, n_cal=N_CAL) -> clone``
    A throwaway CLONE of ``model`` with its weights, whose BatchNorm moving statistics were settled by ``n_cal`` train-mode forward passes of batches of
    ``CAL_BATCH`` selection images (no gradient, no weight change). ``model`` is bitwise untouched.

``epoch_zero(model, data, loss, n_cal=N_CAL) -> EpochZero``
    ``EpochZero(loss, ratio, reading, logit_abs_max)``: the clone's mean loss on the selection split, its eval loss over its train-mode loss on the first
    batch (near 1 for a settled clone), its :class:`Reading` and the largest absolute class logit it emits.

``loaded_zero(model, data, loss) -> (mean loss, Reading)``
    The epoch-zero numbers of an ``init`` run: ``model`` holds trained weights (and their BatchNorm statistics), so it is read as it is in eval mode,
    through one compiled forward, with nothing calibrated and nothing updated. There is no ratio: a train-mode pass over a loaded model would move its
    statistics. :raises NoGroundTruth / ValueError: as :func:`map_of`.

``prior_statistics(data)`` / ``prior_detector(data)``
    The per-class ``(mean width, mean height, share)`` of the fit labels (normalized), and the :class:`Reading` of a detector that puts that box at the centre of
    every image scored by the class share.

``classes_above_zero(per_class)`` / ``classes_with_ground_truth(per_class)``
    How many classes have a finite AP50 above 0 / a finite AP50 at all (a class with no ground truth is NaN and counts in neither).

``MapCallback(data, forward=None, split="select")`` and ``MAP_KEYS``
    A ``keras.callbacks.Callback`` writing ``val_map50`` and ``val_map5095`` into the epoch logs at EVERY epoch end (the CSV freezes its header from its
    first row); a failed reading is NaN, never 0.0. ``MapCallback.readings`` lists the readings in epoch order of this process.

``scorer_of(data, forward=None)``
    The ``(model, ds) -> {"map50", "map5095"}`` seam of ``classification_run.check_best_checkpoint``: the selection ground truth for ``data.select_ds`` and
    the test one for ``data.test_ds``, never ``model.evaluate``. :raises ValueError: for another stream.

``detection_epoch_figure(data, out_dir, title)``
    :param data: a ``DetectionBatches``; the figure's images are the first :data:`OVERLAY_IMAGES` images of the FIRST selection batch that
        carry at least one trained box (the first ones in stream order; no random choice is made, so no generator exists to seed or to move),
        topped up with images without a box when the batch has fewer. :param out_dir: the figures' directory. :param title: the run's model name.
    :return: a :class:`~train.common.classification_viz.EpochFigureCallback` that writes ``epoch_NNN_detections.png`` after epoch 1, every
        ``max(1, epochs // 20)`` epochs and at the end: each image with its ground-truth boxes (green, solid, the class) and the model's
        detections of score :data:`OVERLAY_SCORE` or more, at most :data:`OVERLAY_TOP` (red, dashed, class and score), through the instrument's own
        decode and per-class NMS at the instrument's own geometry. It runs one graph-compiled ``training=False`` forward of the model on the fixed
        images (BatchNorm statistics do not move, no random number is drawn), so the run's numbers are the same with and without it.

``ServedDecode(side, num_classes, reg_max=REG_MAX, strides=STRIDES)``
    A ``keras.layers.Layer``: the model's raw output to ``(batch, anchors, 4 + classes)``, boxes ``x1, y1, x2, y2`` divided by ``side`` (normalized, unclipped) and
    sigmoid scores, in ``keras.ops`` only (what an exported file runs after the model; NMS stays with the caller). ``get_config`` holds the four arguments.
    :raises ValueError: (from ``reshape``) for a last dimension that is not ``4 * reg_max + num_classes`` or an anchor count that is not the side's.

``build_loss(num_classes, size)`` / ``check_loss(loss, model)``
    The library loss (``create_yolov12_multitask_loss``, detection only) built for one image size, one class count and one ``reg_max``, and the check that a
    built loss is the model's (the library checks neither): :raises ValueError: naming the anchors, the classes or the reg_max that differ.
"""

import dataclasses
import os
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import keras
import numpy as np
import tensorflow as tf

from dl_techniques.callbacks.coco_map_callback import NoGroundTruth, build_results, score_detections
from dl_techniques.losses.yolo12_multitask_loss import create_yolov12_multitask_loss
from dl_techniques.utils.logger import logger
from dl_techniques.utils.yolo_decode import decode_predictions, make_anchors_np, nms_per_class
from train.api.detection_args import DECODE, REG_MAX, STRIDES

# ---------------------------------------------------------------------

#: The monitor and its twin, as the callback writes them into the epoch logs.
MAP_KEYS = ("val_map50", "val_map5095")

#: The calibration of epoch zero and of every null draw (D-007, D-027, D-035): ``N_CAL`` train-mode passes of ``CAL_BATCH`` images.
N_CAL = 50
CAL_BATCH = 8
#: Selection images the calibration cycles over.
CAL_IMAGES = 64

#: The overlay figure: how many images, the lowest score drawn (the legacy COCO trainer's) and how many detections per image.
OVERLAY_IMAGES = 4
OVERLAY_SCORE = 0.3
OVERLAY_TOP = 5

#: What a failed scoring can raise: pycocotools asserts, indexes and keys, and the arithmetic around it. NOT every exception: a bug of this module is a traceback.
SCORING_FAILURES = (AssertionError, IndexError, KeyError, RuntimeError, TypeError, ValueError)

NAN = float("nan")


class Reading(NamedTuple):
    """One COCO reading of a model on a split; see the module contract."""

    ap50: float
    ap5095: float
    per_class: Dict[int, float]


@dataclasses.dataclass(frozen=True, eq=False)
class GroundTruth:
    """The ground truth of one split and the geometry its detections are decoded with; see :func:`ground_truth_of`."""

    coco: Any
    image_ids: List[int]
    sizes_hw: Dict[int, Tuple[int, int]]
    idx_to_cat_id: Dict[int, int]
    image_size: int
    num_classes: int
    reg_max: int
    anchors: np.ndarray
    strides_px: np.ndarray

    @property
    def cat_ids(self) -> List[int]:
        return [self.idx_to_cat_id[i] for i in range(self.num_classes)]


def ground_truth_of(data: Any, split: str = "select") -> GroundTruth:
    """Return the :class:`GroundTruth` of ``split`` of ``data``; see the module contract."""
    if split not in ("select", "test"):
        raise ValueError(f"split must be 'select' or 'test', got {split!r}")
    ids = getattr(data, f"{split}_ids").tolist()
    sizes = getattr(data, f"{split}_sizes").tolist()
    size = int(data.input_shape[0])
    anchors, strides_px = make_anchors_np((size, size), STRIDES)
    return GroundTruth(
        coco=getattr(data, f"{split}_gt"), image_ids=[int(i) for i in ids], sizes_hw={int(i): (int(h), int(w)) for i, (h, w) in zip(ids, sizes)},
        idx_to_cat_id=dict(data.idx_to_cat_id), image_size=size, num_classes=int(data.num_classes), reg_max=REG_MAX, anchors=anchors, strides_px=strides_px)


def compiled_forward(model: Any, training: bool = False) -> Callable[[Any], Any]:
    """Return a graph-compiled ``images -> output`` call of ``model``; see the module contract."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-035
    # The instrument and the calibration run the model through ONE `tf.function`, never an eager `model(x)` in a loop: every grouped convolution of a
    # YOLOv12 model retraces its XLA function on each eager call (2.2 to 2.5 s per batch of 50, MEASURED), so an eager instrument would cost 25 s per
    # 500 images and the 50 calibration passes 2 minutes at every epoch zero, against 2 s and 15 s compiled. The batch is the signature's None, so
    # a ragged last batch does not trace again. Do NOT replace this by `model(images, training=False)` or `model.predict` "for simplicity".
    spec = tf.TensorSpec([None, *tuple(model.input_shape)[1:]], tf.float32)

    @tf.function(input_signature=[spec], autograph=False)
    def forward(images: Any) -> Any:
        return model(images, training=training)

    return forward


def _images_of(batch: Any) -> Any:
    return batch[0] if isinstance(batch, (tuple, list)) else batch


def map_of(model: Any, ds: Any, gt: GroundTruth, forward: Optional[Callable[[Any], Any]] = None) -> Reading:
    """Return the :class:`Reading` of ``model`` on the stream ``ds``; see the module contract."""
    cats = gt.cat_ids
    # An empty list scores nothing and costs nothing, but it raises `NoGroundTruth` FIRST: a selection set with no non-crowd annotation is refused before
    # the model runs, never scored as 0.0 and never read as NaN.
    score_detections(gt.coco, [], gt.image_ids, cats)
    if forward is None:
        forward = compiled_forward(model)
    per_image: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for batch in ds:
        output = np.asarray(forward(_images_of(batch)))
        if not np.isfinite(output).all():
            logger.warning("map_of: the model's output holds a non-finite value, so the reading is NaN (the run is DIVERGED by design)")
            return Reading(NAN, NAN, {})
        decoded = decode_predictions(
            output, gt.anchors, gt.strides_px, reg_max=gt.reg_max, num_classes=gt.num_classes, score_threshold=DECODE["score_threshold"])
        for boxes, scores, classes in decoded:
            per_image.append(nms_per_class(
                boxes, scores, classes, iou_threshold=DECODE["nms_iou"], max_per_class=DECODE["max_per_class"], max_total=DECODE["max_total"]))
    if len(per_image) != len(gt.image_ids):
        raise ValueError(f"the stream gave {len(per_image)} images but the ground truth has {len(gt.image_ids)}: the order contract is broken")
    try:
        results = build_results(per_image, gt.image_ids, gt.sizes_hw, gt.idx_to_cat_id, gt.image_size)
        return Reading(*score_detections(gt.coco, results, gt.image_ids, cats))
    except NoGroundTruth:
        raise  # a ValueError too, but a refusal and not a failure to score
    except SCORING_FAILURES as exc:
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-006
        # A scoring failure is NaN WITH its cause logged, never 0.0: a broken instrument must not read as a model that learned nothing, and a NaN in the
        # monitor ends the run as DIVERGED (`run_summary.non_finite_metrics`) with the cause in the log. "Nothing detected" is not a failure: it is 0.0
        # (`score_detections`). Do NOT catch `Exception`, and do NOT return 0.0 here.
        logger.warning(f"map_of: scoring failed ({type(exc).__name__}: {exc}), so the reading is NaN")
        return Reading(NAN, NAN, {})


def classes_above_zero(per_class: Dict[int, float]) -> int:
    """Return how many classes have a finite AP50 above 0 (a class with no ground truth is NaN and is not counted)."""
    return sum(1 for value in per_class.values() if np.isfinite(value) and value > 0.0)


def classes_with_ground_truth(per_class: Dict[int, float]) -> int:
    """Return how many classes have a finite AP50 (the classes with non-crowd ground truth in the evaluated images)."""
    return sum(1 for value in per_class.values() if np.isfinite(value))


# ---------------------------------------------------------------------
# Epoch zero: a BatchNorm-calibrated clone
# ---------------------------------------------------------------------


def _calibration_batches(data: Any) -> List[np.ndarray]:
    images: List[np.ndarray] = []
    for batch in data.select_ds:
        images.extend(np.asarray(_images_of(batch)))
        if len(images) >= CAL_IMAGES:
            break
    pool = np.asarray(images[:CAL_IMAGES], dtype=np.float32)
    return [pool[i:i + CAL_BATCH] for i in range(0, len(pool), CAL_BATCH)]


def _calibrate(model: Any, data: Any, n_cal: int) -> Tuple[Any, Callable[[Any], Any]]:
    """Return ``(clone, train-mode forward of the clone)`` after ``n_cal`` passes; see :func:`calibrated_clone`."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-007
    # An untrained model read in eval mode is SATURATED (BatchNorm statistics at mean 0, variance 1: class logits near 1e8, every anchor above the score floor,
    # eval loss a million times the train loss), so an epoch zero or a null read on it compares a bar with a degenerate model. The reading is taken on a
    # CLONE whose statistics were settled by `n_cal` train-mode passes (D-027: 50, the smallest value that passes P1's two bounds on the CPU and the GPU), and
    # the LIVE model is never put in train mode here: its weights, its statistics and its random state are the run's. Do NOT calibrate `model` itself
    # "to save the clone" (the run would start from statistics no gradient step produced), and do NOT read epoch zero on the uncalibrated model.
    clone = type(model).from_config(model.get_config())
    clone.build(tuple(model.input_shape))
    clone.set_weights(model.get_weights())
    train_forward = compiled_forward(clone, training=True)
    batches = _calibration_batches(data)
    if not batches:
        raise ValueError("the selection stream holds no image to calibrate the BatchNorm statistics with")
    for step in range(n_cal):
        train_forward(batches[step % len(batches)])
    return clone, train_forward


def calibrated_clone(model: Any, data: Any, n_cal: int = N_CAL) -> Any:
    """Return the BatchNorm-calibrated throwaway clone of ``model``; see the module contract."""
    return _calibrate(model, data, n_cal)[0]


class EpochZero(NamedTuple):
    """The epoch-zero numbers of a model: see :func:`epoch_zero`."""

    loss: float
    ratio: float
    reading: Reading
    logit_abs_max: float


def _loss_and_logits(forward: Callable[[Any], Any], loss: Any, ds: Any, classes: int) -> Tuple[float, float]:
    """Return ``(mean loss over the stream, largest absolute class logit)`` of the compiled ``forward`` (the loss is the run's, called on the outputs)."""
    total, count, largest = 0.0, 0, 0.0
    for images, labels in ds:
        output = forward(images)
        total += float(loss(labels, output)) * int(images.shape[0])
        count += int(images.shape[0])
        largest = max(largest, float(np.abs(np.asarray(output)[..., -classes:]).max()))
    return total / count, largest


def _read(model: Any, forward: Callable[[Any], Any], data: Any, loss: Any) -> Tuple[Reading, float, float]:
    """Return ``(reading, mean loss, largest absolute class logit)`` of ``model`` through ``forward`` on the selection split (eval mode, nothing updated)."""
    reading = map_of(model, data.select_ds, ground_truth_of(data), forward=forward)
    mean_loss, largest = _loss_and_logits(forward, loss, data.select_ds, int(data.num_classes))
    return reading, mean_loss, largest


def epoch_zero(model: Any, data: Any, loss: Any, n_cal: int = N_CAL) -> EpochZero:
    """Return the :class:`EpochZero` of ``model`` read on its calibrated clone; see the module contract."""
    clone, train_forward = _calibrate(model, data, n_cal)
    forward = compiled_forward(clone)
    reading, mean_loss, largest = _read(clone, forward, data, loss)
    images, labels = next(iter(data.select_ds))
    # The ratio of a settled clone is near 1: the eval loss of its statistics over the train-mode loss of the same batch (P1's second bound was at most 2).
    ratio = float(loss(labels, forward(images))) / float(loss(labels, train_forward(images)))
    logger.info(f"epoch zero (the BatchNorm-calibrated clone, {n_cal} passes): loss {mean_loss:.6g}, eval over train {ratio:.3g}, AP50 {reading.ap50:.6f}")
    return EpochZero(mean_loss, ratio, reading, largest)


def loaded_zero(model: Any, data: Any, loss: Any) -> Tuple[float, Reading]:
    """Return ``(mean loss, Reading)`` of ``model`` as it is on the selection split; see the module contract."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-064
    # The weights of an `init` run are TRAINED: their BatchNorm statistics are the source's, so the reading is taken on the model itself, in eval mode, and nothing
    # is calibrated (a calibrated clone would replace a trained statistic by the average of 50 batches and read another model). It must also never put the live
    # model in train mode (that moves the moving statistics, which is why `epoch_zero` clones), so there is no train-mode reference and no ratio here. Do NOT call
    # `_calibrate` or `calibrated_clone` from this function, and do NOT read the loss through `model.evaluate` (the instrument and the loss share one forward).
    reading, mean_loss, largest = _read(model, compiled_forward(model), data, loss)
    logger.info(f"epoch zero (the loaded weights, as they are): loss {mean_loss:.6g}, AP50 {reading.ap50:.6f}, largest class logit {largest:.3g}")
    return mean_loss, reading


# ---------------------------------------------------------------------
# The two baselines the bar adds a margin to
# ---------------------------------------------------------------------


def prior_statistics(data: Any) -> Dict[int, Tuple[float, float, float]]:
    """Return ``{class index: (mean width, mean height, share)}`` of the fit labels (normalized boxes; a pad row and a masked box are left out)."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-053
    # The prior detector's statistics come from the cache's FIT labels (20,000 images by default), never from the 470 MB train2017 json: a run never parses
    # that file (D-003), and the labels hold the same per-class boxes the loss trains on. P9 measured its prior on every train box (849,949), so this prior is
    # an estimate of it from a subset; the bar reads the number of THIS run's prior, not P9's. Do NOT read the train json here, and do NOT count a pad row
    # (class -1) or a masked box (sum of its corners 0) as a box.
    labels = np.load(os.path.join(data.cache_path, "fit_labels.npy")).reshape(-1, 5)
    rows = labels[(labels[:, 0] >= 0) & (labels[:, 1:].sum(axis=1) > 0)]
    stats: Dict[int, Tuple[float, float, float]] = {}
    for cls in np.unique(rows[:, 0]):
        mine = rows[rows[:, 0] == cls]
        stats[int(cls)] = (float((mine[:, 3] - mine[:, 1]).mean()), float((mine[:, 4] - mine[:, 2]).mean()), len(mine) / len(rows))
    return stats


def prior_detector(data: Any) -> Reading:
    """Return the :class:`Reading` of the prior detector: every class's mean box at the centre of every image, scored by the class share."""
    gt = ground_truth_of(data)
    stats = prior_statistics(data)
    size = float(gt.image_size)
    classes = sorted(stats)
    boxes = np.asarray([[(0.5 - stats[c][0] / 2) * size, (0.5 - stats[c][1] / 2) * size, (0.5 + stats[c][0] / 2) * size, (0.5 + stats[c][1] / 2) * size]
                        for c in classes], dtype=np.float64)
    scores = np.asarray([stats[c][2] for c in classes], dtype=np.float64)
    one_image = (boxes, scores, np.asarray(classes))
    results = build_results([one_image] * len(gt.image_ids), gt.image_ids, gt.sizes_hw, gt.idx_to_cat_id, gt.image_size)
    return Reading(*score_detections(gt.coco, results, gt.image_ids, gt.cat_ids))


# ---------------------------------------------------------------------
# The callback and the seam
# ---------------------------------------------------------------------


class MapCallback(keras.callbacks.Callback):
    """Write ``val_map50`` and ``val_map5095`` into the epoch logs at every epoch end; see the module contract."""

    def __init__(self, data: Any, forward: Optional[Callable[[Any], Any]] = None, split: str = "select") -> None:
        super().__init__()
        self._ds = getattr(data, f"{split}_ds")
        self._gt = ground_truth_of(data, split)
        self._forward = forward
        self.readings: List[Reading] = []

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if logs is None:
            raise ValueError("MapCallback writes into the epoch logs, which Keras gave as None")
        if self._forward is None:
            self._forward = compiled_forward(self.model)
        reading = map_of(self.model, self._ds, self._gt, forward=self._forward)
        self.readings.append(reading)
        logs[MAP_KEYS[0]] = float(reading.ap50)
        logs[MAP_KEYS[1]] = float(reading.ap5095)


def scorer_of(data: Any, forward: Optional[Callable[[Any], Any]] = None) -> Callable[[Any, Any], Dict[str, float]]:
    """Return the ``(model, ds) -> {"map50", "map5095"}`` seam of the check of a reloaded checkpoint; see the module contract."""
    truth = {id(data.select_ds): ground_truth_of(data, "select"), id(data.test_ds): ground_truth_of(data, "test")}

    def score(model: Any, ds: Any) -> Dict[str, float]:
        gt = truth.get(id(ds))
        if gt is None:
            raise ValueError("the instrument scores the selection stream or the test stream of its data, and this is neither the selection nor the test stream")
        reading = map_of(model, ds, gt, forward=forward)
        return {"map50": float(reading.ap50), "map5095": float(reading.ap5095)}

    return score


# ---------------------------------------------------------------------
# The per-epoch box overlay (moved from the legacy COCO trainer's ``COCOVisualizationCallback``)
# ---------------------------------------------------------------------


def _draw_overlay(path: Any, images: np.ndarray, truth: List[np.ndarray], found: List[Tuple[np.ndarray, np.ndarray, np.ndarray]], names: Any,
                  title: str) -> None:
    """Write one PNG: each image with its ground-truth boxes (green) and its detections (red); ``truth`` and ``found`` hold pixel boxes."""
    from matplotlib import patches

    from dl_techniques.utils.matplotlib_backend import import_pyplot

    plt = import_pyplot()
    side = images.shape[1]
    columns = 2 if len(images) > 1 else 1
    rows = -(-len(images) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 5 * rows), squeeze=False)
    try:
        for index, ax in enumerate(axes.ravel()):
            if index >= len(images):
                ax.axis("off")
                continue
            ax.imshow(np.clip(images[index], 0.0, 1.0))
            ax.set_xlim(0, side)
            ax.set_ylim(side, 0)
            ax.axis("off")
            for row in truth[index]:
                x1, y1, x2, y2 = (float(v) * side for v in row[1:5])
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="green", facecolor="none", alpha=0.9))
                ax.text(x1, y1, str(names[int(row[0])]), color="white", fontsize=7, va="top",
                        clip_on=True, bbox=dict(boxstyle="round,pad=0.15", facecolor="green", alpha=0.8, linewidth=0))
            boxes, scores, classes = found[index]
            for box, score, cls in zip(boxes, scores, classes):
                x1, y1, x2, y2 = (float(v) for v in box)
                ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="red", linestyle="--", facecolor="none", alpha=0.9))
                ax.text(x1, y2, f"{names[int(cls)]} {float(score):.2f}", color="white", fontsize=7, va="bottom",
                        clip_on=True, bbox=dict(boxstyle="round,pad=0.15", facecolor="red", alpha=0.8, linewidth=0))
            ax.set_title(f"image {index}: {len(truth[index])} ground truth, {len(boxes)} detected", fontsize=9)
        fig.legend(handles=[patches.Patch(color="green", label="ground truth"), patches.Patch(color="red", label="detections")],
                   loc="upper right", fontsize=8)
        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(str(path), dpi=100)
    finally:
        plt.close(fig)


def detection_epoch_figure(data: Any, out_dir: Any, title: str) -> Any:
    """Return the per-epoch detection overlay callback of a run; see the module contract."""
    from pathlib import Path

    from train.common.classification_viz import EpochFigureCallback

    # DECISION plan-2026-12-02T123554-0cf2bb0d/D-025
    # The overlay MOVED here from `yolo12/train_coco.py` (`COCOVisualizationCallback`, deleted with that trainer) and was changed in three ways on purpose.
    # (1) It decodes with the instrument's decode and per-class NMS (`decode_predictions`, `nms_per_class`), not the legacy per-anchor decoder, which
    # ran no NMS (every anchor above the score drew its own overlapping box) and, past 100 candidates, sorted them ascending and took the first five (the
    # LOWEST scores of the top hundred); what the figure shows is what the mAP instrument scores. (2) The images are the first ones WITH a trained box, in stream order: no random choice is made, so no
    # generator exists to be seeded or to advance. Do NOT sample the images with `np.random` or `tf.random`, and do NOT draw them from `train_ds` (the
    # stateless train stream is keyed on the run's seed and a draw from it is a read of the stream the fit consumes). (3) It runs its OWN compiled forward
    # (one trace) rather than the MapCallback's, so the two callbacks stay independent. The legacy segmentation panel is not moved: the task is detection only.
    images, labels = (np.asarray(array) for array in next(iter(data.select_ds)))
    boxed = (labels[..., 0] >= 0).any(axis=1)
    chosen = np.concatenate([np.flatnonzero(boxed), np.flatnonzero(~boxed)])[:OVERLAY_IMAGES]
    images, labels = images[chosen], labels[chosen]
    truth = [row[row[:, 0] >= 0] for row in labels]
    gt = ground_truth_of(data)
    names = list(data.class_names)
    directory = Path(out_dir)
    forwards: List[Callable[[Any], Any]] = []

    def draw(model: Any, completed: int, logs: Dict[str, Any]) -> str:
        if not forwards:
            forwards.append(compiled_forward(model))
        output = np.asarray(forwards[0](images))
        decoded = decode_predictions(output, gt.anchors, gt.strides_px, reg_max=gt.reg_max, num_classes=gt.num_classes, score_threshold=OVERLAY_SCORE)
        found = []
        for boxes, scores, classes in decoded:
            boxes, scores, classes = nms_per_class(
                boxes, scores, classes, iou_threshold=DECODE["nms_iou"], max_per_class=DECODE["max_per_class"], max_total=DECODE["max_total"])
            # Clipped to the image (an anchor near the edge can reach past it, and the legacy figure clipped too); a box with no area left is not drawn.
            boxes = np.clip(boxes, 0.0, float(gt.image_size))
            inside = np.flatnonzero(((boxes[:, 2] - boxes[:, 0]) >= 1.0) & ((boxes[:, 3] - boxes[:, 1]) >= 1.0))
            top = inside[np.argsort(-scores[inside])[:OVERLAY_TOP]]
            found.append((boxes[top], scores[top], classes[top]))
        name = f"epoch_{completed:03d}_detections.png"
        value = logs.get("val_map50")
        suffix = f"after epoch {completed}" + ("" if value is None else f", val AP50 {float(value):.3f}")
        _draw_overlay(directory / name, images, truth, found, names, f"{title}: {suffix} (selection images, score >= {OVERLAY_SCORE:g}, top {OVERLAY_TOP})")
        return name

    return EpochFigureCallback(draw, "detection overlay")


# ---------------------------------------------------------------------
# The served decode (what an exported file runs after the model)
# ---------------------------------------------------------------------


@keras.saving.register_keras_serializable(package="train_detection")
class ServedDecode(keras.layers.Layer):
    """The raw head ``(batch, anchors, 4 * reg_max + classes)`` to ``(batch, anchors, 4 + classes)``: boxes ``x1, y1, x2, y2`` NORMALIZED to ``[0, 1]`` of the
    side (unclipped) and sigmoid class scores; ``keras.ops`` only, so the same layer is traced by every export format; see the module contract."""

    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-060
    # The decode lives in the FILE of an exported detector, as a registered layer of this package (the tokenizer's and the forecaster's precedent), because
    # `train.api` may not import keras at module scope and the library has no keras-ops decode. It is the twin of `dl_techniques.utils.yolo_decode`'s numpy
    # decode (DFL softmax expectation, anchor centres at `(j + 0.5) * stride`, sigmoid): the test compares them within the P5 bound at 128 and 320 px. Do NOT
    # move NMS into it (a data-dependent output length no format traces), do NOT emit pixel boxes (the relative tflite bound would then be 0.04 to 0.06 on
    # the scores too, D-012), and do NOT move the class into `dl_techniques` to make the `.keras` file load without `train` (a library change outside this task).

    def __init__(self, side: int, num_classes: int, reg_max: int = REG_MAX, strides: Any = STRIDES, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.side, self.num_classes, self.reg_max, self.strides_config = int(side), int(num_classes), int(reg_max), tuple(int(s) for s in strides)
        anchors, strides_px = make_anchors_np((self.side, self.side), self.strides_config)
        self._centres, self._strides_px = anchors.astype("float32"), strides_px.astype("float32")

    def call(self, x: Any) -> Any:
        anchors, bins = self._centres.shape[0], self.reg_max
        probs = keras.ops.softmax(keras.ops.reshape(x[..., : 4 * bins], (-1, anchors, 4, bins)), axis=-1)
        distance = keras.ops.sum(probs * keras.ops.arange(bins, dtype="float32"), axis=-1) * keras.ops.convert_to_tensor(self._strides_px)
        centres = keras.ops.convert_to_tensor(self._centres)
        boxes = keras.ops.concatenate([centres - distance[..., :2], centres + distance[..., 2:]], axis=-1) / float(self.side)
        return keras.ops.concatenate([boxes, keras.ops.sigmoid(x[..., 4 * bins :])], axis=-1)

    def compute_output_shape(self, input_shape: Any) -> Tuple[Any, ...]:
        return (input_shape[0], input_shape[1], 4 + self.num_classes)

    def get_config(self) -> Dict[str, Any]:
        return {**super().get_config(), "side": self.side, "num_classes": self.num_classes, "reg_max": self.reg_max, "strides": list(self.strides_config)}


# ---------------------------------------------------------------------
# The loss
# ---------------------------------------------------------------------


def build_loss(num_classes: int, size: int) -> Any:
    """Return the library detection loss built for ``size``, ``num_classes`` and the detector's ``reg_max``; see the module contract."""
    return create_yolov12_multitask_loss(tasks=["detection"], num_detection_classes=num_classes, input_shape=(size, size), reg_max=REG_MAX)


def check_loss(loss: Any, model: Any) -> None:
    """Raise ``ValueError`` unless ``loss`` is built for the anchors, the classes and the ``reg_max`` of ``model``; see the module contract."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-015
    # The library loss bakes its anchors for ONE image size and reads the class count and `reg_max` from its constructor; nothing checks them against the
    # model, and a stream of another size with the same anchor count, or another class count, would train on a loss that is silently wrong. This is the
    # check, and it reads the model's OWN graph and config. There is no wrapper class (a `.keras` file holding one would load only where `train` imports).
    config = loss.get_config()
    side = int(config["input_shape"][0])
    anchors = sum((side // stride) ** 2 for stride in STRIDES)
    output = tuple(model.output_shape)
    model_config = model.get_config()
    lines: List[str] = []
    if int(config["input_shape"][1]) != side or output[1] != anchors:
        lines.append(f"the loss is built for {anchors} anchors (a {tuple(config['input_shape'])} image) but the model has {output[1]} anchors")
    if config["num_detection_classes"] != model_config["num_detection_classes"]:
        lines.append(f"the loss is built for {config['num_detection_classes']} classes but the model has {model_config['num_detection_classes']} classes")
    if config["reg_max"] != model_config["reg_max"]:
        lines.append(f"the loss is built for reg_max {config['reg_max']} but the model has reg_max {model_config['reg_max']}")
    if lines:
        raise ValueError("; ".join(lines))
