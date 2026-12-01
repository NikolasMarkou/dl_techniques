"""The ``object_detection`` arguments of ``python -m train``: the data group, the transform group, the metric group, the geometry and the facts.

The ``object_detection`` task trains the repository's YOLOv12 detector (detection only) on a seeded subset of COCO 2017 train2017 that a cache
holds at one square size, selects the best epoch by the COCO AP50 of a held-out selection split, and scores val2017 once after ``fit``.
``DetectionData`` names the COCO directory, the cache and the two counts; ``DetectionTransformArgs`` is the one size every image is stretched to;
``DetectionMetricArgs`` is the metric group, which pins the monitor and its direction. Every option that cannot apply is REFUSED, never ignored.

Interface contract
------------------
``TASK`` / ``FAMILY`` / ``DATASET``
    ``"object_detection"``, its one family ``"yolo12"`` (whose row :mod:`train.api.detection_models` builds) and the one dataset ``"coco"``.

``WATCH_METRIC`` / ``WATCH_MODE``
    ``"val_map50"`` and ``"max"``, the only metric and direction :class:`DetectionMetricArgs` accepts. The library resolves ``val_map50`` to mode
    ``min`` (``map50`` is not one of its maximised tokens), which would keep the WORST epoch; a test holds that control and the pin.

``STRIDES`` / ``STRIDE`` / ``REG_MAX`` / ``IMAGE_SIZE``
    The detector's feature strides ``(8, 16, 32)``, the largest of them (every image side must be a multiple of it: other sides fail at build with an
    unreadable concatenation error), the DFL width 16 the record states, and the default side 320 (the cache's). A test holds the first three equal
    to the built model.

``BOX_FORMAT`` / ``RESIZE`` / ``DECODE``
    What the record states: a box is ``"xyxy"``, an image is ``"stretch"``-ed onto the square, and the shared decode's four defaults (``score_threshold``,
    ``nms_iou``, ``max_per_class``, ``max_total``). The instrument, ``predict`` and the export check read this one mapping.

``DetectionData``
    Frozen :class:`~train.api.config.StrictConfig`. ``dataset`` is required (``coco``); ``format`` is ``coco``. ``root`` (the COCO 2017 directory)
    and ``cache_dir`` (where the cache lives) default to ``None``, the loader's and the data layer's own defaults; ``max_train_images`` and
    ``select_images`` default to ``None``, the data layer's 20,000 and 500. ``max_boxes`` is no key: the data layer fixes it. ``problems(prefix)``
    names a count below 1.

``DetectionTransformArgs``
    ``image_size`` (``"auto"`` is the size the data reports, 320): the side every image is stretched to. There is no ``augment`` key: the one
    augmentation is a stateless horizontal flip that is always on.

``DetectionMetricArgs``
    ``watch_metric`` and ``watch_mode`` (auto is :data:`WATCH_METRIC` and :data:`WATCH_MODE`; no other value is accepted: the bar is a statement about
    the BEST selection ``val_map50``, so the checkpoint that is saved and reloaded must be that epoch). ``problems`` refuses any other metric or
    direction by key.

``read_detection_data_file(path)`` / ``load_detection_data_config(data)``
    :param data: a config (returned as is), a mapping, or the path of a YAML file holding one (a relative ``root`` or ``cache_dir`` is made
        absolute against the file).
    :return: the validated config / the mapping in the YAML file.
    :raises ConfigError: for a file that cannot be read or a value that is not a mapping; ``ConfigValidationError`` for any invalid key.

``side_problem(side)`` / ``check_side(side)``
    :param side: any value; no type is assumed.
    :return: (``side_problem``) why ``side`` cannot be an image side (not a positive int, not a multiple of :data:`STRIDE`) as a phrase that
        continues "<side> ...", or ``None``. The ONE statement of the rule; the family row's ``stride`` says the same number.
    :raises ConfigError: (``check_side``) naming ``transform_args.image_size`` and the nearest multiples. Pure: no file, no tensor.

``cache_request(data, image_size, seed)``
    :return: the keyword arguments of ``train.common.detection_data.check_cache`` / ``build_cache`` / ``load_detection_batches`` for this
        request (the data layer's defaults filled in for a ``None``, ``max_test_images`` ``None``, ``max_boxes`` its constant). The task's
        ``build_data`` and the pre-claim check read this one function, so what is checked is what is loaded.

``detection_facts(data, requested_image_size, seed)``
    :param requested_image_size: ``transform_args.image_size``, or ``None`` for :data:`IMAGE_SIZE`.
    :return: ``DataFacts("coco", num_classes, image_size)`` with the class count READ from the cache's json (never typed here). Runs before
        ``setup_gpu`` and before the run directory is claimed: path tests and two small json reads, no image, no tensor.
    :raises ConfigError: for a side that is not a multiple of 32 (before any file is read), a root that is not a COCO 2017 directory, a
        ``cache_dir`` inside a git tree, no cache, an incomplete one or one built for another size, seed or count (each says what to do), and a selection
        split with no non-crowd annotation (nothing to score).

Import rule
-----------
Module scope imports only the standard library and ``train.api``; the data layer (which imports TensorFlow) is imported inside the two functions
that read it, so ``python -m train object_detection help`` stays free of TensorFlow.
"""

import dataclasses
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from .args import AutoContext, _is_auto, _recipe_values, _with_values, is_count
from .config import AUTO, Auto, StrictConfig, join_path
from .data_args import DataFacts, load_data_group, read_data_file
from .errors import ConfigError

# ---------------------------------------------------------------------

TASK = "object_detection"
FAMILY = "yolo12"
DATASET = "coco"

#: The one metric and direction the bar can describe.
WATCH_METRIC = "val_map50"
WATCH_MODE = "max"

#: The detector's feature strides, the largest of them, the DFL bin count the record states and the default side (the cache's).
STRIDES = (8, 16, 32)
STRIDE = STRIDES[-1]
REG_MAX = 16
IMAGE_SIZE = 320

#: What a box is and how the image reaches the model, as the record states it, and the decode the instrument, ``predict`` and the export check share
#: (one function, ``dl_techniques.utils.yolo_decode``): the candidates above ``score_threshold`` are cut per class by NMS at ``nms_iou``.
BOX_FORMAT = "xyxy"
RESIZE = "stretch"
DECODE = {"score_threshold": 0.01, "nms_iou": 0.45, "max_per_class": 100, "max_total": 300}

#: The keys of ``data`` that name a path: a YAML file's relative ones are made absolute against the file.
PATH_KEYS = ("root", "cache_dir")

_Dataset = Literal[DATASET]  # type: ignore[valid-type]


@dataclasses.dataclass(frozen=True)
class DetectionData(StrictConfig):
    """The images of an object_detection run: the COCO directory, the cache and the two counts; see the module contract."""

    dataset: _Dataset = dataclasses.field(
        metadata={
            "help": "coco: COCO 2017, read through a cache of train2017 and val2017 images stretched to one square size. A seeded subset of "
            "train2017 is fit, a disjoint seeded subset is the selection split that picks the best epoch, and val2017 is scored once after fit"
        }
    )
    format: Literal["coco"] = dataclasses.field(default="coco", metadata={"help": "the layout of the images and annotations; the only value"})
    root: Optional[str] = dataclasses.field(
        default=None,
        metadata={
            "help": "the COCO 2017 directory (annotations/instances_train2017.json, instances_val2017.json, train2017/, val2017/); "
            "null is /media/arxwn/data0_4tb/datasets/coco_2017. Read only"
        },
    )
    cache_dir: Optional[str] = dataclasses.field(
        default=None,
        metadata={
            "help": "where the cache of this request lives (a directory named for its size and digest, built once with "
            "train.common.detection_data.build_cache and never built by a run); null is /media/arxwn/data0_4tb/derived. A directory inside "
            "a git tree is refused"
        },
    )
    max_train_images: Optional[int] = dataclasses.field(
        default=None,
        metadata={"help": "train2017 images the model fits; null is 20,000. The cache holds exactly this many, so another count needs its own cache"},
    )
    select_images: Optional[int] = dataclasses.field(
        default=None,
        metadata={
            "help": "held-out train2017 images that select the best epoch (never fit); null is 500. Another count needs its own cache"
        },
    )

    def problems(self, prefix: str) -> List[str]:
        """Name a count below 1, at its dotted path."""
        lines: List[str] = []
        for name in ("max_train_images", "select_images"):
            value = getattr(self, name)
            if value is not None and value < 1:
                lines.append(f"Invalid value for {join_path(prefix, name)!r}: expected a positive int or null, got {value!r}")
        return lines


@dataclasses.dataclass(frozen=True)
class DetectionTransformArgs(StrictConfig):
    """The side every image is stretched to; read by the object_detection task."""

    image_size: Auto[int] = dataclasses.field(
        default=AUTO,
        metadata={
            "help": f"side length of the square every image is stretched to (the whole image, no padding); it must be a multiple of {STRIDE}; "
            f"auto is {IMAGE_SIZE}. A cache is built for one size, so another size needs its own cache"
        },
    )

    def problems(self, prefix: str) -> List[str]:
        """Name an explicit ``image_size`` below 1."""
        if not _is_auto(self.image_size) and self.image_size < 1:
            return [f"Invalid value for {join_path(prefix, 'image_size')!r}: expected a positive int, got {self.image_size!r}"]
        return []

    def resolve_auto(self, context: AutoContext) -> "DetectionTransformArgs":
        """Fill ``image_size`` from the data's facts."""
        found = _recipe_values(self, context, "transform_args", skip=("image_size",))
        if _is_auto(self.image_size):
            if not is_count(context.image_size):
                raise ConfigError(
                    f"The data reports image_size {context.image_size!r}; transform_args.image_size = auto needs a positive integer. "
                    "Set transform_args.image_size."
                )
            found["image_size"] = context.image_size
        return _with_values(self, "transform_args", found)


@dataclasses.dataclass(frozen=True)
class DetectionMetricArgs(StrictConfig):
    """The metric that selects the checkpoint; read by the object_detection task."""

    watch_metric: Auto[str] = dataclasses.field(
        default=AUTO,
        metadata={
            "help": f"metric that picks the best epoch: {WATCH_METRIC}, the COCO AP at IoU 0.5 of the selection split, the only value accepted "
            f"(the bar is about its best value); auto is {WATCH_METRIC}"
        },
    )
    watch_mode: Auto[Literal["min", "max"]] = dataclasses.field(
        default=AUTO,
        metadata={"help": f"{WATCH_MODE}, the only value accepted (an average precision: the best epoch is its maximum); auto is {WATCH_MODE}"},
    )

    def problems(self, prefix: str) -> List[str]:
        """Name a ``watch_metric`` other than ``val_map50`` and a ``watch_mode`` other than ``max``."""
        lines: List[str] = []
        for name, only in (("watch_metric", WATCH_METRIC), ("watch_mode", WATCH_MODE)):
            value = getattr(self, name)
            if not _is_auto(value) and value != only:
                lines.append(
                    f"Invalid value for {join_path(prefix, name)!r}: expected auto or {only!r}, got {value!r}; the success bar is a statement "
                    f"about the best {WATCH_METRIC} of the selection split, so the saved best checkpoint must be that epoch ({WATCH_METRIC!r} "
                    f"with mode {WATCH_MODE!r}); the library reads {WATCH_METRIC!r} as a metric to MINIMISE unless the mode is pinned, which "
                    "would save the worst epoch"
                )
        return lines

    def resolve_auto(self, context: AutoContext) -> "DetectionMetricArgs":
        """Fill both fields from the recipe, which names the direction: the library's own reading of the metric would be ``min``."""
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-005
        # The direction comes from the RECIPE (`watch_mode: max`), never from `_watch_values`, which asks the library to read it off the metric's
        # name: `resolve_monitor_mode("val_map50")` is `min` (the token `map50` is not in its maximised list), so the checkpoint and the stopper would
        # keep the WORST epoch and the run would still end with a number. Do NOT use `_watch_values` here, and do NOT drop the recipe's mode "because
        # the group pins it": a recipe without it leaves the field unresolved, which `assert_resolved` reports, instead of resolving it wrongly.
        return _with_values(self, "metric_args", _recipe_values(self, context, "metric_args"))


# ---------------------------------------------------------------------
# The config from a mapping or a file
# ---------------------------------------------------------------------


def read_detection_data_file(path: Union[str, Path]) -> Dict[str, Any]:
    """Return the mapping in the YAML file ``path``, its relative ``root`` and ``cache_dir`` anchored to the file."""
    return read_data_file(path, PATH_KEYS)


def load_detection_data_config(data: Any) -> DetectionData:
    """Return the data config for a mapping, a YAML path or an instance; see the module contract."""
    return load_data_group(DetectionData, data, read_detection_data_file)


# ---------------------------------------------------------------------
# The geometry, refused before any file is read
# ---------------------------------------------------------------------


def side_problem(side: Any) -> Optional[str]:
    """Return why ``side`` cannot be an image side, ``None`` when it can; see the module contract."""
    if not is_count(side):
        return "is not a positive int"
    if side % STRIDE:
        return (
            f"is not a multiple of {STRIDE}: the detector's feature maps are at strides {', '.join(map(str, STRIDES))}, and another side fails "
            "at build with an unreadable concatenation error"
        )
    return None


def check_side(side: Any) -> None:
    """Refuse an image side that is not a positive multiple of :data:`STRIDE`; see the module contract."""
    reason = side_problem(side)
    if reason is None:
        return
    nearest = ""
    if is_count(side):
        below = side // STRIDE * STRIDE
        nearest = f"; use {below} or {below + STRIDE}" if below else f"; use {STRIDE}"
    raise ConfigError(f"Invalid value for 'transform_args.image_size': {side!r} {reason}{nearest}")


# ---------------------------------------------------------------------
# The request the data layer is asked for, and what is known before it is loaded
# ---------------------------------------------------------------------


def cache_request(data: DetectionData, image_size: int, seed: int) -> Dict[str, Any]:
    """Return the keyword arguments of the data layer's cache functions for ``data``; see the module contract."""
    from dl_techniques.datasets.vision.coco_multitask_local import COCO_DEFAULT_ROOT
    from train.common import detection_data

    return dict(
        root=COCO_DEFAULT_ROOT if data.root is None else data.root,
        cache_dir=detection_data.DEFAULT_CACHE_DIR if data.cache_dir is None else data.cache_dir,
        image_size=image_size, seed=seed,
        max_train_images=detection_data.DEFAULT_FIT_IMAGES if data.max_train_images is None else data.max_train_images,
        select_images=detection_data.DEFAULT_SELECT_IMAGES if data.select_images is None else data.select_images,
        max_test_images=None, max_boxes=detection_data.MAX_BOXES,
    )


def detection_facts(data: DetectionData, requested_image_size: Optional[int], seed: int) -> DataFacts:
    """Return the facts of a data config before it is loaded, refusing a request that has no cache; see the module contract."""
    size = IMAGE_SIZE if requested_image_size is None else requested_image_size
    check_side(size)
    from train.common import detection_data

    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-047
    # The side is refused BEFORE the cache is looked at: a side of 100 would otherwise be told "no cache for this request, build one", and the user
    # would spend ten minutes building a cache that no model can read. The class count is READ from the cache's json (80 for COCO, never typed
    # here: a number typed here is a number that stops being the data's the day the json changes), and a cache of another request is refused by
    # `check_cache`, the data layer's own digest, so what is checked here is what `load_detection_batches` will open. Do NOT build a missing
    # cache from here (a run never writes 7.8 GB), and do NOT catch the refusal into a warning.
    try:
        info = detection_data.check_cache(**cache_request(data, size, seed))
    except detection_data.DetectionDataError as exc:
        raise ConfigError(f"Invalid value for 'data': the detection data of this request is not ready: {exc}") from exc
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-059
    # A selection set with no non-crowd annotation has nothing a detection can score (a crowd region is an ignore region): refused here, before the claim, and
    # not by the first epoch's reading (D-006). The slim ground truth is a few hundred kilobytes. Do NOT leave it to `map_of`, which refuses after the claim.
    with open(os.path.join(info.path, "select_gt.json"), encoding="utf-8") as handle:
        if not any(not ann.get("iscrowd", 0) for ann in json.load(handle)["annotations"]):
            raise ConfigError(
                "Invalid value for 'data': the selection images of this request carry no non-crowd annotation, so there is nothing to score; raise "
                "data.select_images (and build the cache for it) or change the seed")
    return DataFacts(dataset=DATASET, num_classes=len(info.meta["class_names"]), image_size=size)
