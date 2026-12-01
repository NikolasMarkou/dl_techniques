"""Predict with a trained ``object_detection`` run: :class:`DetectionPredictor`, the ``.npy`` writer of ``predict`` and the export row of a detector.

``train.api.predictor.load_model`` returns a :class:`DetectionPredictor` when the run's ``task.json`` says ``object_detection``. The file a detection run
saves returns the raw head ``(batch, anchors, 4 * reg_max + classes)``: DFL logits for four box edges, then class logits. What a user wants is boxes. The
answer of ``predict`` is one ``(n, 6)`` array per image, ``x1, y1, x2, y2, score, class``, in the image's ORIGINAL pixels: the image is stretched onto the
square by the one stretch the cache and the scorer use (:func:`train.common.detection_data.stretch_resize`), run through the model ONE image at a time,
decoded and cut by non-maximum suppression with the record's numbers (the one decode of the instrument, ``dl_techniques.utils.yolo_decode``), and the boxes
are mapped back by the one inverse of the stretch (``dl_techniques.callbacks.coco_map_callback.stretch_inverse_boxes``), so what is written is what is scored.

Interface contract
------------------
``DetectionPredictor(model, record)`` / ``DetectionPredictor.predict(x)``
    :param model: the loaded detector. :param record: an ``object_detection`` record that passed :func:`train.api.predictor.check_record`.
    :param x: one image or several (a list or tuple, or a 4-D ``uint8`` array); each a path to a picture or a ``uint8`` array ``(H, W)``, ``(H, W, 1)`` or
        ``(H, W, 3)``.
    :return: ``{"detections": [array, ...]}``, ALWAYS a list, one float32 ``(n, 6)`` array per image in the order given (``(0, 6)`` when nothing reaches
        ``decode.score_threshold``). The columns are :data:`COLUMNS`; the class column is the index into the record's ``class_names``. The answer of an image
        does not depend on the images beside it, and the same bytes give the same bits on every call. :raises ConfigError: for an unreadable image, an empty
        list, a non-finite model output or one that is not ``(1, anchors, 4 * reg_max + classes)``.

``original_pixel_rows(boxes, scores, classes, height, width, size)``
    The pure last step: ``(M, 4)`` xyxy boxes in pixels of the ``size`` square to the ``(n, 6)`` rows in the original ``height`` x ``width`` pixels, the
    corners cut to the picture and a box left with no area dropped (the scorer drops it too). :return: float32 ``(n, 6)``, ``n <= M``.

``write_predictions(predictor, files, out)``
    Create the directory ``out`` (it must not exist), write ``<stem>.npy`` (the float32 ``(n, 6)`` array, ``numpy.save``) for each of ``files`` and, LAST,
    ``index.json``: ``{"output", "note", "columns", "class_names", "detections": [{"path", "file", "shape", "count"}, ...]}``. A run that fails half way
    leaves its arrays and no ``index.json``. :raises ConfigError: for two files with one stem, an ``out`` that exists, or any error of ``predict``.

``served(model, record)`` / ``check_export(record, format, shape)`` / ``export_note(record)`` / ``EXPORT_REFUSALS``
    The ``EXPORT_RULES`` row (``shape_of`` is the record's ``(side, side, channels)``). ``served`` returns the functional ``keras.Model`` image to
    ``(batch, anchors, 4 + classes)``: the model then :class:`train.common.detection_run.ServedDecode` (boxes normalized by the side, sigmoid scores; NMS stays
    with the caller). It raises :class:`ConfigError`, before anything is written, for a model that is not the record's (another size, anchors or class count).
    ``check_export`` raises :class:`ConfigError`, before anything is written, for a ``shape`` that is not the record's and for a cell of
    :data:`EXPORT_REFUSALS` (``onnx``, with its cause).

Import rule
-----------
Module scope imports the standard library and ``train.api`` only; ``numpy``, ``keras`` and ``train.common`` are imported inside functions.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .depth_predictor import ARRAY_SUFFIX, write_array
from .detection_args import FAMILY, TASK as DETECTION
from .errors import ConfigError
from .exporting import check_free
from .predictor import check_record, refuse_export_cell
from .run_dir import TASK_FILE
from .segmentation_predictor import INDEX_NAME, items_of, mask_names

#: The columns of every array of ``predict``, in order.
COLUMNS = ("x1", "y1", "x2", "y2", "score", "class")

#: What an answer of ``predict`` is, in ``index.json``.
OUTPUT = "detections"
OUTPUT_NOTE = (
    "one float32 array (n, 6) per image, rows x1, y1, x2, y2, score, class in the ORIGINAL pixels of the image (the image is stretched onto the square the "
    "model was trained at, so a box maps back by original / input_size per axis, cut to the picture); class indexes the class_names of this file; "
    "non-maximum suppression has been applied with the decode of task.json"
)

#: Why ``onnx`` of a detector is refused, measured (D-012, D-029): every grouped convolution of YOLOv12 (the stem, every class branch) is lowered by Keras 3.8 to an
#: XLA function that tf2onnx leaves as a ``StatefulPartitionedCall`` node.
ONNX_CAUSE = (
    "Keras 3.8 lowers every grouped Conv2D (the stem and every class branch of YOLOv12 have one) to an XLA-compiled function that tf2onnx cannot convert, so the "
    "exporter writes a file and reports success that onnxruntime then refuses to load (INVALID_GRAPH); choose keras or saved_model, or tflite, which is written "
    "only when its own check passes (test_the_refusal_of_onnx_still_has_its_reason says when this stops being true)"
)

# DECISION plan-2026-11-29T183107-d5e5ea4c/D-062
# `onnx` is refused HERE, by name, before anything is written (the shared `export` has no load check for it, so the unrefused path writes an invalid file and
# says it succeeded). The other three cells are offered because P5 and this step's own table measured them against the served function at two sizes. Do NOT
# offer onnx by patching a private Keras module (D-012: Keras internals cannot be tested across versions here), and do NOT drop the row because a Keras
# release looks newer: the control test says when the premise is gone.
EXPORT_REFUSALS: Dict[Tuple[str, str], str] = {(FAMILY, "onnx"): ONNX_CAUSE}


# ---------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------


def read_image(item: Any, size: int) -> Tuple[Any, Tuple[int, int]]:
    """Return ``(uint8 (size, size, 3) stretched image, (original height, original width))`` of one path or array; see the module contract."""
    import numpy as np

    from train.common.detection_data import load_stretched, stretch_resize

    if isinstance(item, (str, os.PathLike)):
        path = os.fspath(item)
        if not os.path.isfile(path):
            raise ConfigError(f"Invalid image: {path!r} is not a file")
        try:
            return load_stretched(path, size)
        except OSError as exc:  # PIL's UnidentifiedImageError is one, and so is a file that cannot be read
            raise ConfigError(f"Invalid image: {path} cannot be read as a picture ({type(exc).__name__}: {exc})") from exc
    if isinstance(item, np.ndarray) and item.dtype == np.uint8 and (item.ndim == 2 or (item.ndim == 3 and item.shape[2] in (1, 3))):
        return stretch_resize(item[..., 0] if item.ndim == 3 and item.shape[2] == 1 else item, size), (int(item.shape[0]), int(item.shape[1]))
    shown = f"an array {item.shape} of {item.dtype}" if isinstance(item, np.ndarray) else f"a {type(item).__name__}"
    raise ConfigError(f"Invalid image: expected a path or a uint8 array (height, width) or (height, width, 3), got {shown}")


def original_pixel_rows(boxes: Any, scores: Any, classes: Any, height: int, width: int, size: int) -> Any:
    """Return the float32 ``(n, 6)`` rows of ``boxes`` in the original ``height`` x ``width`` pixels; see the module contract."""
    import numpy as np

    from dl_techniques.callbacks.coco_map_callback import stretch_inverse_boxes

    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-063
    # The inverse is `stretch_inverse_boxes`, the scorer's own (one home, D-042), and a box the cut leaves with no area is dropped as `build_results` drops it:
    # what `predict` writes is what the instrument scores. Do NOT write a second inverse here and do NOT keep the zero-area rows "for completeness".
    cut = stretch_inverse_boxes(boxes, height, width, size)
    keep = (cut[:, 2] > cut[:, 0]) & (cut[:, 3] > cut[:, 1])
    rows = np.concatenate([cut[keep], np.asarray(scores, np.float64)[keep, None], np.asarray(classes, np.float64)[keep, None]], axis=1)
    return rows.astype(np.float32)


class DetectionPredictor:
    """A loaded detector and the preprocessing it was trained with; see the module contract.

    :param model: the loaded detector. :param record: an ``object_detection`` record that passed :func:`train.api.predictor.check_record`.
    """

    def __init__(self, model: Any, record: Mapping[str, Any]) -> None:
        check_record(dict(record), "<given>")
        if record["task"] != DETECTION:
            raise ConfigError(f"Invalid {TASK_FILE} <given>: the task is {record['task']!r} but this predictor serves {DETECTION!r} only")
        self.model = model
        self.record = dict(record)
        #: ``forward(images) -> raw head``; ``None`` is the graph-compiled call of the model, built on first use (an eager call costs seconds, D-035).
        self.forward: Optional[Any] = None
        self._anchors: Optional[Tuple[Any, Any]] = None

    def _raw(self, stretched: Any) -> Any:
        """Return the model's raw head ``(anchors, 4 * reg_max + classes)`` of one stretched image."""
        import numpy as np

        from train.common.detection_data import PIXEL_SCALE

        if self.forward is None:
            from train.common.detection_run import compiled_forward

            self.forward = compiled_forward(self.model)
        raw = np.asarray(self.forward((stretched.astype(np.float32) * np.float32(PIXEL_SCALE))[None]))
        wanted = (1, sum((self.record["input_size"][0] // s) * (self.record["input_size"][1] // s) for s in self.record["strides"]),
                  4 * self.record["reg_max"] + len(self.record["class_names"]))
        if raw.shape != wanted:
            raise ConfigError(f"The model gives {raw.shape} for one image but {TASK_FILE} names {wanted}; the file and the model are not from one run")
        if not np.isfinite(raw).all():
            raise ConfigError("The model's output holds a non-finite value (NaN or infinity), so there is nothing to decode; the weights are broken")
        return raw

    def _detections(self, item: Any) -> Any:
        """Return the ``(n, 6)`` rows of one image."""
        from dl_techniques.utils.yolo_decode import decode_predictions, make_anchors_np, nms_per_class

        record = self.record
        size = record["input_size"][0]
        stretched, (height, width) = read_image(item, size)
        if self._anchors is None:
            self._anchors = make_anchors_np(tuple(record["input_size"]), record["strides"])
        wanted = record["decode"]
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-061
        # ONE forward per image, never a batch: a batch of 4 differs from four batches of 1 by 7e-6 in the raw head (measured, CPU), enough to move a score's
        # last bits, so an image's answer would depend on the folder it sits in. The compiled forward costs a few hundredths of a second per image after one
        # trace. Do NOT batch the images "for speed" (a test predicts the same image alone, beside others and reversed and compares bytes).
        (boxes, scores, classes), = decode_predictions(
            self._raw(stretched), *self._anchors, reg_max=record["reg_max"], num_classes=len(record["class_names"]), score_threshold=wanted["score_threshold"])
        boxes, scores, classes = nms_per_class(
            boxes, scores, classes, iou_threshold=wanted["nms_iou"], max_per_class=wanted["max_per_class"], max_total=wanted["max_total"])
        return original_pixel_rows(boxes, scores, classes, height, width, size)

    def predict(self, x: Any) -> Dict[str, Any]:
        """Return ``{"detections": [array, ...]}`` for ``x``; see the module contract."""
        return {OUTPUT: [self._detections(item) for item in items_of(x)]}


# ---------------------------------------------------------------------
# The command line's output
# ---------------------------------------------------------------------


def write_predictions(predictor: DetectionPredictor, files: Sequence[Path], out: Path) -> None:
    """Write one ``.npy`` per file and ``index.json`` into the new directory ``out``; see the module contract."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-063
    # The FIFTH `.npy` writer, beside depth's, pretrain's, the tokenizer's and dino's, sharing what they share (mask_names, check_free, INDEX_NAME, the .npy
    # suffix and the no-truncate write_array). Its index adds `columns`, `class_names` and a `count` per image (an array of rows needs them to be read), so it
    # is not one more copy of dino's, and it predicts and writes ONE file at a time (the model runs one image at a time anyway, D-061), so a failure at the
    # n-th file leaves exactly n - 1 arrays. Do NOT generalize one writer for the five here (three shipped writers and their tests would change in a phase that
    # owns none of them), do NOT write `index.json` before the arrays (it says the run finished), and do NOT copy write_array back here.
    names = mask_names(files, ARRAY_SUFFIX)
    check_free(out, "out", "predict")
    out.mkdir(parents=True)
    entries: List[Dict[str, Any]] = []
    for file, name in zip(files, names):
        one = predictor.predict(str(file))[OUTPUT][0]
        write_array(out / name, one)
        entries.append({"path": str(file), "file": name, "shape": [int(side) for side in one.shape], "count": int(one.shape[0])})
    with open(out / INDEX_NAME, "x") as handle:
        json.dump(
            {"output": OUTPUT, "note": OUTPUT_NOTE, "columns": list(COLUMNS), "class_names": list(predictor.record["class_names"]), OUTPUT: entries},
            handle, indent=2)
        handle.write("\n")


# ---------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------


def check_model(model: Any, record: Mapping[str, Any]) -> None:
    """Raise :class:`ConfigError` unless ``model`` takes the record's image and emits the record's anchors and class count; see the module contract."""
    height, width = record["input_size"]
    wanted_input = (height, width, record["channels"])
    anchors = sum((height // stride) * (width // stride) for stride in record["strides"])
    classes = len(record["class_names"])
    own, output = tuple(model.input_shape[1:]), tuple(model.output_shape)
    problems: List[str] = []
    if own != wanted_input:
        problems.append(f"the model takes images of {own} but {TASK_FILE} names {wanted_input}")
    if len(output) != 3:
        problems.append(f"the model has {len(output)} output dimensions, not (batch, anchors, width)")
    elif output[1] != anchors:
        problems.append(f"the model emits {output[1]} anchors but the size and strides of {TASK_FILE} give {anchors}")
    elif output[2] != 4 * record["reg_max"] + classes:
        problems.append(f"the model has a head of {output[2] - 4 * record['reg_max']} classes but {TASK_FILE} names {classes} classes")
    if problems:
        raise ConfigError(f"Invalid value for 'model': {'; '.join(problems)}; the file and the record are not from one run")


def served(model: Any, record: Mapping[str, Any]) -> Any:
    """Return the functional ``keras.Model`` every format runs: an image in ``[0, 1]`` to boxes and scores; see the module contract."""
    import keras

    from train.common.detection_run import ServedDecode

    check_model(model, record)
    height, width = record["input_size"]
    image = keras.Input(batch_shape=(None, height, width, record["channels"]), name="image")
    decode = ServedDecode(side=height, num_classes=len(record["class_names"]), reg_max=record["reg_max"], strides=record["strides"])
    return keras.Model(image, decode(model(image, training=False)), name="served_detector")


def check_export(record: Mapping[str, Any], format: str, shape: Sequence[Optional[int]]) -> None:
    """Raise :class:`ConfigError` for another size or a refused cell; see the module contract."""
    wanted = (*record["input_size"], record["channels"])
    if tuple(shape) != wanted:
        raise ConfigError(
            f"Invalid value for 'input_shape': {tuple(shape)} is not the trained size {wanted} (height, width, channels) of this {DETECTION} model; its anchors "
            "are the grids of that size, so it is exported at that size and a file of another size would be a new model"
        )
    refuse_export_cell(EXPORT_REFUSALS, record, format)


def export_note(record: Mapping[str, Any]) -> str:
    """Return the sentence logged beside an exported detector."""
    height, width = record["input_size"]
    anchors = sum((height // stride) * (width // stride) for stride in record["strides"])
    classes = len(record["class_names"])
    return (
        f"the exported model takes float32 images (batch, {height}, {width}, {record['channels']}), the trained size only, with pixels scaled to [0, 1] and "
        f"nothing else (no mean, no std); it returns (batch, {anchors}, {4 + classes}): for each of the {anchors} anchors the box x1, y1, x2, y2 normalized to "
        f"[0, 1] of the image side (not clipped; multiply by the original width and height, and clip) and the {classes} class scores, sigmoid, in the order of "
        "class_names. It is NOT a list of detections: non-maximum suppression (per class, at the iou of the decode in this file) and the score threshold are "
        "yours. keras and saved_model are written; tflite is written only when its own check against the served function passes (a refused cell writes "
        "no .tflite and no record and leaves the SavedModel it was converted from beside it); onnx is refused (" + ONNX_CAUSE.split(";")[0] + "). The .keras "
        "file names ServedDecode, a class of the "
        "train package (the wheel does not ship it), so it loads only where train is importable"
    )
