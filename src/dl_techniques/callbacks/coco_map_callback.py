"""COCO mAP evaluation callback for YOLOv12 detection models.

On every ``frequency`` validation epoch, runs the model over a local COCO
val loader, decodes YOLOv12 predictions via :mod:`dl_techniques.utils.yolo_decode`,
applies per-class NMS, remaps contiguous class indices back to COCO's
non-contiguous category IDs, and scores via ``pycocotools.cocoeval.COCOeval``.
Writes two metrics into the epoch ``logs`` dict so CSVLogger / TensorBoard /
TrainingCurvesCallback all pick them up:

- ``val_map50``    — mAP at IoU 0.50 (COCOeval stats[1])
- ``val_map5095``  — mean mAP over IoU 0.50..0.95 step 0.05 (COCOeval stats[0])

pycocotools is required (declared in the ``data`` extra of ``pyproject.toml``).
A model that really emits zero detections on images that have ground truth
scores a true 0.0.  Every other outcome that is not a measurement (the model
raising, the output missing the detection key, ``loadRes`` rejecting the
results, no ground truth among the evaluated images) logs NaN, never 0.0: a
fabricated zero is saved by ``ModelCheckpoint(save_best_only, mode="max")`` as
the best epoch, while NaN counts as a non-improvement for both Keras monitors
and keeps the History and CSV columns stable.

The result builder and the scorer are module-level functions,
:func:`build_results` and :func:`score_detections`, so that a caller with no
``PyDataset`` loader (the ``object_detection`` task of ``python -m train``)
scores through the SAME code; the callback calls them and holds no copy.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Dict, List, Optional, Sequence, Tuple

import keras
import numpy as np

# ------------------------------------------------------------------------------
# local imports
# ------------------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.yolo_decode import (
    decode_predictions,
    make_anchors_np,
    nms_per_class,
)

# ------------------------------------------------------------------------------

try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "pycocotools is required for COCOMAPCallback. Install with "
        "`.venv/bin/pip install pycocotools`."
    ) from e


class NoGroundTruth(ValueError):
    """The evaluated images carry no non-crowd annotation: there is nothing to score (refused, never scored)."""


def stretch_inverse_boxes(boxes: np.ndarray, height: int, width: int, image_size: int) -> np.ndarray:
    """Map ``(M, 4)`` xyxy boxes from the square ``image_size`` input back to the ORIGINAL pixels of a ``height`` x ``width`` image.

    Interface contract: the inverse of the stretch resize (the whole original image is stretched onto the square, so no crop and no
    letterbox) is ``orig / image_size`` per axis, ``width`` on x and ``height`` on y, computed in float64; the corners are CUT to the image
    (``[0, width]`` and ``[0, height]``), never shifted.  The ONE home of the inverse: :func:`build_results` (the mAP mapping) and the
    ``object_detection`` task's ``predict`` both call it, so what is scored is what is written.  Failure mode: none (any input shape
    that broadcasts as ``(M, 4)`` is accepted; ``M = 0`` gives an empty ``(0, 4)`` array).

    :returns: ``(M, 4)`` float64, ``x1, y1, x2, y2`` clipped; a box with no area left has ``x2 <= x1`` or ``y2 <= y1``.
    """
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-042: this is the ONE inverse of the stretch resize. `train.common.detection_data` (the
    # cache, `predict`) imports it; do NOT copy its arithmetic into another module (a second inverse kept "in lockstep" is how a scorer
    # and a writer come to disagree by a pixel) and do NOT take the width from the unclipped corners (D-040 below).
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-040: clip the corners first and take the width from the CLIPPED corners.
    # The pre-lift builder took the width before clipping, so a box overhanging the left or top edge kept its full width
    # and was shifted inward (x1 -5, x2 30 became 0 to 35 instead of 0 to 30). Do NOT restore that form.
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scale = np.array([width, height, width, height], dtype=np.float64) / float(image_size)
    limit = np.array([width, height, width, height], dtype=np.float64)
    return np.clip(b * scale, 0.0, limit)


def build_results(
    per_image: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    image_ids: Sequence[int],
    sizes_hw: Dict[int, Tuple[int, int]],
    idx_to_cat_id: Dict[int, int],
    image_size: int,
) -> List[Dict[str, Any]]:
    """Turn per-image detections at the training size into COCO result dicts in original pixels.

    Interface contract: ``per_image[i]`` is the ``(boxes, scores, classes)`` of image ``image_ids[i]`` after NMS,
    ``boxes`` ``(M, 4)`` xyxy in pixels of the square ``image_size`` input.  The inverse of the stretch resize is
    ``orig / image_size`` per axis (width on x, height on y), computed in float64; a box is CUT to the image
    (``x1, y1`` clipped to ``[0, W]``, ``[0, H]`` and then ``x2, y2`` clipped, so an overhang past the left or top edge
    narrows the box, it does not shift it).  A box with no area left, a class missing from ``idx_to_cat_id`` and an
    image with no box are dropped.  Failure mode: an id absent from ``sizes_hw`` raises ``KeyError``.

    :param per_image: One ``(boxes, scores, classes)`` triple per image.
    :param image_ids: COCO image ids, parallel to ``per_image``.
    :param sizes_hw: ``{image id: (height, width)}`` in original pixels.
    :param idx_to_cat_id: Model class index to COCO category id.
    :param image_size: The training-time square size the boxes are in.
    :returns: ``[{"image_id", "category_id", "bbox": [x, y, w, h], "score"}]`` in the order of ``per_image``.
    """
    results: List[Dict[str, Any]] = []
    for (boxes, scores, classes), image_id in zip(per_image, image_ids):
        if len(boxes) == 0:
            continue
        orig_h, orig_w = sizes_hw[int(image_id)]
        x1, y1, x2, y2 = stretch_inverse_boxes(boxes, orig_h, orig_w, image_size).T
        w = np.clip(x2 - x1, 0, None)
        h = np.clip(y2 - y1, 0, None)
        for j in range(len(x1)):
            cat_id = idx_to_cat_id.get(int(classes[j]))
            if cat_id is None or w[j] <= 0 or h[j] <= 0:
                continue
            results.append({
                "image_id": int(image_id),
                "category_id": int(cat_id),
                "bbox": [float(x1[j]), float(y1[j]), float(w[j]), float(h[j])],
                "score": float(scores[j]),
            })
    return results


def score_detections(
    coco_gt: COCO,
    detections: List[Dict[str, Any]],
    image_ids: Sequence[int],
    cat_ids: Sequence[int],
    suppress_stdout: bool = True,
) -> Tuple[float, float, Dict[int, float]]:
    """Score COCO result dicts against an in-memory ground truth with ``pycocotools``.

    Interface contract: ``detections`` are the dicts of :func:`build_results`; only the ``image_ids`` and the
    ``cat_ids`` are evaluated.  "Has ground truth" means a NON-CROWD annotation (a crowd region is an ignore region,
    not something a detection can score against).  Returns ``(ap50, ap5095, per_class_ap50)``:

    - no non-crowd annotation on the evaluated images: :class:`NoGroundTruth` (refused, never a score);
    - an empty ``detections`` with ground truth: ``(0.0, 0.0, {category: 0.0 for a class with ground truth, NaN for
      the others})``, a true zero, because ``loadRes`` rejects an empty list;
    - otherwise ``COCOeval``; a negative statistic (no ground truth for the metric) is NaN; ``per_class_ap50[c]`` is
      the AP at IoU 0.50 of category ``c`` and NaN when ``c`` has no ground truth on the evaluated images, so the mean
      of the finite values equals ``ap50``.

    Failure mode: a result on an image absent from ``coco_gt`` (``loadRes``) and any other pycocotools failure
    PROPAGATE; the caller decides what a failure is worth (the callback logs NaN), this function never returns a score
    for one.

    :param coco_gt: The ground truth (a ``pycocotools.coco.COCO``), crowd boxes included.
    :param detections: COCO result dicts, original pixels, ``bbox`` xywh.
    :param image_ids: The evaluated image ids.
    :param cat_ids: The COCO category ids scored (``COCOeval.params.catIds``).
    :param suppress_stdout: Swallow ``summarize()``'s prints.
    :raises NoGroundTruth: No non-crowd annotation among ``image_ids``.
    """
    ids = sorted(set(int(i) for i in image_ids))
    cats = [int(c) for c in cat_ids]
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-031: "has ground truth" is a NON-CROWD annotation (a crowd region is an ignore
    # region), and a set with none is refused here, never scored. Do NOT count crowd annotations and do NOT return NaN or 0.0.
    if not coco_gt.getAnnIds(imgIds=ids, catIds=cats, iscrowd=False):
        raise NoGroundTruth(f"none of the {len(ids)} evaluated images carries a non-crowd ground-truth annotation for the requested categories")
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-006: nothing detected on images that have ground truth is a TRUE zero, and
    # every other failure PROPAGATES. Do NOT catch a scoring error here and return 0.0 (a broken instrument would read as a
    # model that learned nothing); the caller decides (the callback logs NaN, the detection task ends the run diverged).
    if not detections:
        with_gt = {int(a["category_id"]) for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=ids, catIds=cats, iscrowd=False))}
        return 0.0, 0.0, {c: (0.0 if c in with_gt else float("nan")) for c in cats}

    ctx = contextlib.redirect_stdout(io.StringIO()) if suppress_stdout else contextlib.nullcontext()
    with ctx:
        coco_dt = coco_gt.loadRes(detections)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        # Restrict evaluation to the images and categories asked for; important when
        # max_eval_batches truncates the val set.
        coco_eval.params.imgIds = ids
        coco_eval.params.catIds = cats
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    # COCOeval.stats layout (per pycocotools):
    #   stats[0] = mAP @ IoU 0.50:0.95
    #   stats[1] = mAP @ IoU 0.50
    # Negative values (-1) mean "no ground truth for this metric": that is
    # not a measured zero, so it is NaN.
    ap50, ap5095 = float(coco_eval.stats[1]), float(coco_eval.stats[0])
    ap50 = float("nan") if (np.isnan(ap50) or ap50 < 0) else ap50
    ap5095 = float("nan") if (np.isnan(ap5095) or ap5095 < 0) else ap5095
    precision = coco_eval.eval["precision"]  # [IoU, recall, class, area, max dets]
    per_class: Dict[int, float] = {}
    for k, cat in enumerate(coco_eval.params.catIds):
        curve = precision[0, :, k, 0, -1]
        curve = curve[curve > -1]
        per_class[int(cat)] = float(curve.mean()) if curve.size else float("nan")
    return ap50, ap5095, per_class


class COCOMAPCallback(keras.callbacks.Callback):
    """Compute COCO mAP at each validation epoch.

    :param val_loader: A :class:`COCO2017MultiTaskLoader` (or compatible) with
        ``emit_boxes=True``.  Must expose ``coco`` (a pycocotools
        :class:`pycocotools.coco.COCO`), ``image_ids`` (ordered list), and
        ``idx_to_cat_id`` (``Dict[int, int]`` mapping model-class-index →
        COCO category id).  ``image_ids`` is read live on every epoch, so a
        loader that reorders itself between epochs (``PyDataset.on_epoch_end``)
        is still scored against the images it actually served.  Do not shuffle
        within an evaluation.
    :param image_size: Training-time square image size ``(H == W)``.  Anchors
        are generated at this size; strides divide it evenly.
    :param num_classes: Number of detection classes emitted by the model.
    :param reg_max: DFL regression bins per edge.
    :param strides: Feature-map strides used by the detection head.
    :param detection_head_key: Name of the dict key in the model output that
        holds detection logits.  Defaults to ``"detection"``.
    :param score_threshold: Candidate cutoff before NMS.  Default 0.01.
    :param iou_threshold: NMS IoU threshold.  Default 0.45.
    :param max_per_class: Max detections per class (pre-merge).  Default 100.
    :param max_total: Max detections per image (post-merge).  Default 300.
    :param frequency: Run every N epochs.  Default 1.  Must be >= 1.
    :param max_eval_batches: Optional cap on the number of val batches
        evaluated per epoch (for quick iteration / smoke runs).  ``None`` =
        full val set.
    :param suppress_stdout: If True (default), swallow pycocotools'
        verbose ``summarize()`` prints.
    :raises ValueError: If ``frequency`` is below 1, naming the value.
    """

    def __init__(
        self,
        val_loader: Any,
        image_size: int,
        num_classes: int,
        reg_max: int,
        strides: Sequence[int],
        detection_head_key: str = "detection",
        score_threshold: float = 0.01,
        iou_threshold: float = 0.45,
        max_per_class: int = 100,
        max_total: int = 300,
        frequency: int = 1,
        max_eval_batches: Optional[int] = None,
        suppress_stdout: bool = True,
    ) -> None:
        super().__init__()
        # DECISION plan-2026-11-11T131349-13b28b37/D-021: a cadence below 1 is
        # refused, not clamped. This used to be `max(1, int(frequency))`, which
        # turned the typo `frequency=0` into "every epoch" with no message.
        # Do not restore the clamp. Pinned by
        # tests/test_callbacks/test_cadence_is_validated.py.
        if frequency < 1:
            raise ValueError(f"frequency must be >= 1, got {frequency}")
        self.val_loader = val_loader
        self.image_size = int(image_size)
        self.num_classes = int(num_classes)
        self.reg_max = int(reg_max)
        self.strides = tuple(int(s) for s in strides)
        self.detection_head_key = detection_head_key
        self.score_threshold = float(score_threshold)
        self.iou_threshold = float(iou_threshold)
        self.max_per_class = int(max_per_class)
        self.max_total = int(max_total)
        self.frequency = int(frequency)
        if max_eval_batches is not None and max_eval_batches < 1:
            raise ValueError(f"max_eval_batches must be >= 1, got {max_eval_batches}")
        self.max_eval_batches = max_eval_batches
        self.suppress_stdout = suppress_stdout

        # Validate duck-typed loader
        for attr in ("coco", "image_ids", "idx_to_cat_id", "config"):
            if not hasattr(val_loader, attr):
                raise AttributeError(
                    f"val_loader is missing required attribute {attr!r}"
                )
        self.coco: COCO = val_loader.coco
        self.idx_to_cat_id: Dict[int, int] = dict(val_loader.idx_to_cat_id)

        # Pre-compute anchors once.
        self.anchors_np, self.strides_np = make_anchors_np(
            (self.image_size, self.image_size), self.strides,
        )

        # Cache original image (H, W) lookup.
        self._img_hw: Dict[int, Tuple[int, int]] = {}
        for img_id in val_loader.image_ids:
            info = self.coco.loadImgs(img_id)[0]
            self._img_hw[img_id] = (int(info["height"]), int(info["width"]))

        logger.info(
            f"COCOMAPCallback: {len(val_loader.image_ids)} val images, "
            f"num_classes={num_classes}, reg_max={reg_max}, strides={self.strides}, "
            f"frequency={self.frequency}"
        )

    # ------------------------------------------------------------------
    # Hook
    # ------------------------------------------------------------------

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        if logs is None:
            logs = {}
        if (epoch + 1) % self.frequency != 0:
            return
        try:
            ap50, ap5095 = self._run_eval()
        except Exception as e:
            # DECISION plan-2026-11-11T131349-13b28b37/D-017: NaN, never 0.0.
            # Do not "fall back to a safe score": ModelCheckpoint saves a 0.0 as
            # the first best.  Pinned by TestAFailedEvaluationIsNotAScore.
            logger.warning(
                f"COCOMAPCallback: eval failed: {e}", exc_info=True
            )
            ap50, ap5095 = float("nan"), float("nan")
        logs["val_map50"] = float(ap50)
        logs["val_map5095"] = float(ap5095)
        logger.info(
            f"Epoch {epoch + 1} — val_map50={ap50:.4f}  val_map5095={ap5095:.4f}"
        )

    # ------------------------------------------------------------------
    # Eval pipeline
    # ------------------------------------------------------------------

    def _run_eval(self) -> Tuple[float, float]:
        """Full pipeline: forward → decode → NMS → pycocotools COCOeval.

        :returns: ``(map_at_50, map_at_50_95)``.
        """
        per_image_kept: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        n_batches = len(self.val_loader)
        if self.max_eval_batches is not None:
            n_batches = min(n_batches, int(self.max_eval_batches))

        evaluated_ids: List[int] = []
        cursor = 0
        for bi in range(n_batches):
            batch = self.val_loader[bi]
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            preds = self.model(x, training=False)
            # A detection-ONLY YOLOv12 emits the detection tensor directly
            # rather than a one-entry dict (multitask.py), so accept both
            # shapes.
            det = preds.get(self.detection_head_key) if isinstance(preds, dict) else preds
            if det is None:
                raise RuntimeError(
                    f"model output is missing the "
                    f"'{self.detection_head_key}' key"
                )
            det_np = np.asarray(keras.ops.convert_to_numpy(det))

            per_image = decode_predictions(
                det_np,
                self.anchors_np,
                self.strides_np,
                reg_max=self.reg_max,
                num_classes=self.num_classes,
                score_threshold=self.score_threshold,
            )

            for i, (boxes_px, scores, classes) in enumerate(per_image):
                evaluated_ids.append(int(self.val_loader.image_ids[cursor + i]))
                # Per-class NMS (operates on training-image pixel coords)
                per_image_kept.append(nms_per_class(
                    boxes_px, scores, classes,
                    iou_threshold=self.iou_threshold,
                    max_per_class=self.max_per_class,
                    max_total=self.max_total,
                ))
            cursor += x.shape[0]

        results = build_results(
            per_image_kept, evaluated_ids, self._img_hw, self.idx_to_cat_id, self.image_size,
        )
        return self._score_results(results, evaluated_ids)

    def _score_results(
        self,
        results: List[Dict[str, Any]],
        evaluated_ids: List[int],
    ) -> Tuple[float, float]:
        """Score a list of detection dicts with :func:`score_detections` over every category of ``self.coco``.

        With no detections the score is a true ``(0.0, 0.0)`` when the evaluated images
        (all images when ``evaluated_ids`` is empty) carry ground truth, and
        ``(nan, nan)`` when they carry none (:class:`NoGroundTruth`).  A failure inside
        pycocotools propagates to ``on_epoch_end``, which logs NaN.
        """
        if not evaluated_ids:
            return float("nan"), float("nan")
        try:
            ap50, ap5095, _ = score_detections(
                self.coco,
                results,
                evaluated_ids,
                self.coco.getCatIds(),
                self.suppress_stdout,
            )
        except NoGroundTruth:
            return float("nan"), float("nan")
        return ap50, ap5095

# ------------------------------------------------------------------------------
