"""Data for the ``object_detection`` task: a COCO-layout reader, ONE stretch resize, a 320 px cache and box-aware streams.

A detection run reads COCO from a rotating disk (about 50 to 90 random images per second), parses a 470 MB annotation file (19 s, 3 GB) and
has to keep three things in step that no test of the model can see: the labels it trains on, the ground truth it is scored against, and the
pixels both refer to. This module is the one place all three are made.

- **ONE reader** (:func:`read_instances`). The training labels (:func:`label_rows`), the ground truth of the selection and test splits
  (:func:`ground_truth_dict`) and the ``max_boxes`` truncation all come from its records. A crowd region is ground truth only (an ignore
  region for the scorer) and never a trained box; a degenerate box is dropped by the loader's own rule
  (``COCO2017MultiTaskLoader._normalized_xyxy``) and the label rows equal what ``_build_detection_labels`` builds, row for row.
- **ONE stretch** (:func:`stretch_resize`). The whole original image is stretched onto the square (PIL bilinear, the loader's resize, bit for
  bit); the cache, ``predict`` and the mAP mapping use it, and its inverse for boxes, :func:`stretch_inverse_boxes`, is the one of the
  scorer's result builder (re-exported, not copied).
- **The cache** (:func:`build_cache`, :func:`check_cache`): ``<cache_dir>/coco<size>_<digest>/`` holds, per split (``fit``, ``select``,
  ``test``), uint8 images ``(N, S, S, 3)``, normalized labels ``(N, max_boxes, 5)``, COCO ids and original ``(height, width)``; the slim ground
  truth json of the selection and test splits (every annotation, crowd included, so a run never parses the train json); ``meta.json``; and
  ``complete.json``, written LAST. Every file is written to a partial name and renamed, an existing file is never rewritten, nothing is ever
  deleted, and the digest of the request (size, resize name, seed, counts, ``max_boxes`` and the size and mtime of the two source jsons) is the
  directory name and is checked against the content, so another size, seed or source is refused, never read.
- **The streams** (:func:`load_detection_batches`). The train stream is infinite, ``memmap -> numpy_function(take a row) -> stateless flip of
  image AND boxes -> batch -> prefetch``, keyed on ``(stream seed, counter)`` with no stateful random op and no shuffle; the selection and
  test streams are finite, unshuffled (stream position IS ground-truth id order), keyed on the split seed alone, with the ragged last batch
  kept and a stated length.

This module imports TensorFlow; ``train.api`` imports it inside functions only.

Interface contract
------------------
``read_instances(path) -> Instances``
    :return: ``Instances(images, category_ids, class_names)``: ``images`` an id-sorted tuple of ``ImageRecord(image_id, file_name, width, height,
        annotations)`` (``annotations`` every annotation in file order; ``.boxes`` the non-crowd ones, ``.crowd`` the crowd ones); the category ids
        sorted, ``.cat_index`` their contiguous class indices and ``.idx_to_cat_id`` the inverse.
    :raises DetectionDataError: for a missing or malformed file.
``label_rows(record, cat_index, max_boxes) -> (max_boxes, 5) float32``
    ``[class, x1, y1, x2, y2]`` normalized, ``-1`` pad. The first ``max_boxes`` non-crowd annotations in file order are considered; a degenerate
    one leaves its row a pad row (the loader's rule; the loss masks per row).
``ground_truth_dict(records, instances) -> dict`` / ``build_coco(dict) -> pycocotools COCO``
    The slim in-memory ground truth of ``records`` (every annotation, crowd included) and its indexed pycocotools object.
``stretch_resize(image, size) / load_stretched(path, size) / stretch_inverse_boxes(boxes, height, width, image_size)``
    The one stretch of a PIL image or a uint8 array, of a file (also returning the original ``(height, width)``), and its inverse.
``split_rows(n_train, n_test, seed, max_train_images, select_images, max_test_images=None) -> (fit, select, test)``
    Row indices: exactly ``max_train_images`` fit and ``select_images`` selection rows of a seeded permutation of the train rows, disjoint; the test
    rows are every val row in a seeded order (``max_test_images`` cuts them: a development cost knob the task does not offer).
``cache_digest(**request) / build_cache(**request, workers=None) / check_cache(**request)``
    ``request`` is the mapping of keyword arguments ``root`` (the COCO directory), ``cache_dir`` (a directory outside every git tree),
    ``image_size``, ``seed``, ``max_train_images``, ``select_images``, ``max_test_images`` (``None`` for all of val2017) and ``max_boxes``.
    ``cache_digest`` is the sha256 hex of the inputs; ``build_cache`` returns the cache directory (a no-op on a complete one, resumes an
    incomplete one); ``check_cache`` returns a ``CacheInfo(path, digest, meta, inputs)`` of a complete, matching cache.
    :raises DetectionDataError: a ``cache_dir`` inside a git tree, a root without the two jsons, an undecodable image or one whose pixels
        disagree with the json, an image id in both splits, a pool larger than train2017, no cache, an incomplete cache, a cache built for another
        request (the inputs that differ are named), a file whose size differs from the marker.
``load_detection_batches(**request, batch_size, eval_batch_size, stream_seed) -> DetectionBatches``
    ``stream_seed`` ``None`` means ``seed``. Every argument is keyword only and none has a default (the task's config is the one home of the
    defaults). :raises TypeError / ValueError: a count that is not an ``int`` (a ``bool`` is not) or below 1, a batch larger than the fit rows.
``DetectionBatches``
    ``train_ds`` (infinite, ``(image float32 [0, 1] (B, S, S, 3), label (B, max_boxes, 5))``, whole batches only), ``select_ds`` and ``test_ds``
    (finite, the same element shapes, ragged last batch kept), ``steps_per_epoch`` / ``val_steps`` / ``test_steps``, ``n_train`` / ``n_select`` /
    ``n_test``, ``input_shape``, ``num_classes``, ``class_names``, ``idx_to_cat_id``, ``select_ids`` / ``select_sizes`` and ``test_ids`` /
    ``test_sizes`` (stream order; sizes ``(N, 2)`` ``(height, width)``), ``select_gt`` / ``test_gt`` (pycocotools objects), ``cache_path``,
    ``cache_digest``, the two provenance sentences, ``seed``, ``stream_seed`` and ``request``.
``DetectionBatches.with_stream(completed_steps)``
    :return: the same request on the train stream of ``derive_stream_seed(seed, completed_steps)``; the split, the selection and the test streams
        are the same. :raises TypeError / ValueError: ``None``, a ``bool``, a non-``int`` or a negative count.
"""

import contextlib
import functools
import hashlib
import io
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image
from pycocotools.coco import COCO

from dl_techniques.callbacks.coco_map_callback import stretch_inverse_boxes
from dl_techniques.datasets.vision.coco_multitask_local import COCO2017MultiTaskLoader
from dl_techniques.datasets.vision.splits import seeded_split_indices
from dl_techniques.utils.logger import logger
from train.common.pretrain_data import derive_stream_seed, states_its_length

#: The public surface. `stretch_inverse_boxes` is the scorer's own function, re-exported: the ONE inverse of the stretch.
__all__ = [
    "DEFAULT_CACHE_DIR", "DEFAULT_EVAL_BATCH", "DEFAULT_FIT_IMAGES", "DEFAULT_SELECT_IMAGES", "FORMAT_VERSION", "MAX_BOXES", "PIXEL_SCALE", "RESIZE_NAME",
    "CacheInfo", "DetectionBatches", "DetectionDataError", "ImageRecord", "Instances", "build_cache", "build_coco", "cache_digest", "check_cache",
    "ground_truth_dict", "label_rows", "load_detection_batches", "load_stretched", "mirror_labels", "read_instances", "split_rows",
    "stretch_inverse_boxes", "stretch_resize",
]

#: Bumped when the layout of a cache directory or what its files mean changes (it is part of the digest).
FORMAT_VERSION = 1

#: The name of the one resize function, hashed into the digest: a cache built by another function is another cache.
RESIZE_NAME = "pil_bilinear_stretch"

#: The pixel scale of the loader (``COCOMultiTaskConfig.pixel_scale``): the streams give float32 in ``[0, 1]``.
PIXEL_SCALE = 1.0 / 255.0

# DECISION plan-2026-11-29T183107-d5e5ea4c/D-026
# `max_boxes` is 64: P3 measured the boxes lost to truncation in annotation order over the whole train json, 0.3175 percent at 40 (384 images),
# 0.0102 percent at 64 (87 boxes in 11 images), 0 at 100, and the rule took the smallest value under 0.05 percent. The loss works over every
# padded row (1.66 s per batch of 64 at 100 against 0.78 s at 40 on the CPU), so a larger value costs every step. Do NOT raise it "to be safe"
# and do NOT lower it to 40 (a crowded scene loses its boxes first). The ground truth keeps every box whatever this value is.
MAX_BOXES = 64

DEFAULT_FIT_IMAGES = 20000
DEFAULT_SELECT_IMAGES = 500
#: 50 divides the 500 selection and the 5,000 val2017 images, so neither has a ragged batch at the defaults.
DEFAULT_EVAL_BATCH = 50

#: The derived-data area (never ``data_fast``, never a git tree: D-003). Reading a cache needs no write permission.
DEFAULT_CACHE_DIR = "/media/arxwn/data0_4tb/derived"

SPLITS = ("fit", "select", "test")
_KINDS = ("images", "labels", "ids", "sizes")
_GT_SPLITS = ("select", "test")
_CHUNK = 256
_MARKER = "complete.json"
_META = "meta.json"


class DetectionDataError(ValueError):
    """A refusal of the detection data layer (a bad request, a bad source, a missing or mismatched cache). The message says what to do."""


# ---------------------------------------------------------------------------
# ONE reader
# ---------------------------------------------------------------------------


class Annotation(NamedTuple):
    id: int
    category_id: int
    bbox: Tuple[float, float, float, float]  # pixel xywh in the ORIGINAL image
    area: float
    iscrowd: int


class ImageRecord(NamedTuple):
    image_id: int
    file_name: str
    width: int
    height: int
    annotations: Tuple[Annotation, ...]

    @property
    def boxes(self) -> Tuple[Annotation, ...]:
        """The non-crowd annotations, in file order: the ones a model is trained on and scored against."""
        return tuple(a for a in self.annotations if not a.iscrowd)

    @property
    def crowd(self) -> Tuple[Annotation, ...]:
        """The crowd regions: ground truth only (an ignore region for the scorer), never a trained box."""
        return tuple(a for a in self.annotations if a.iscrowd)


@dataclass(frozen=True)
class Instances:
    """One COCO instances file: its images sorted by id and its categories sorted by id (the class index is the position)."""

    images: Tuple[ImageRecord, ...]
    category_ids: Tuple[int, ...]
    class_names: Tuple[str, ...]

    @functools.cached_property
    def cat_index(self) -> Dict[int, int]:
        return {cid: i for i, cid in enumerate(self.category_ids)}

    @functools.cached_property
    def idx_to_cat_id(self) -> Dict[int, int]:
        return {i: cid for i, cid in enumerate(self.category_ids)}


def read_instances(path: str) -> Instances:
    """Parse one ``instances_*.json`` into id-sorted :class:`ImageRecord` s; see the module contract."""
    try:
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
    except FileNotFoundError as exc:
        raise DetectionDataError(f"{path} does not exist") from exc
    except json.JSONDecodeError as exc:
        raise DetectionDataError(f"{path} is not valid json: {exc}") from exc
    try:
        categories = sorted(document["categories"], key=lambda c: int(c["id"]))
        by_image: Dict[int, List[Annotation]] = {}
        for ann in document["annotations"]:
            bbox = tuple(float(v) for v in ann["bbox"])
            by_image.setdefault(int(ann["image_id"]), []).append(Annotation(
                int(ann["id"]), int(ann["category_id"]), bbox, float(ann.get("area", bbox[2] * bbox[3])), int(ann.get("iscrowd", 0))))
        images = tuple(sorted(
            (ImageRecord(int(im["id"]), str(im["file_name"]), int(im["width"]), int(im["height"]), tuple(by_image.get(int(im["id"]), ())))
             for im in document["images"]), key=lambda record: record.image_id))
        category_ids = tuple(int(c["id"]) for c in categories)
        class_names = tuple(str(c["name"]) for c in categories)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise DetectionDataError(f"{path} is not a COCO instances file ({type(exc).__name__}: {exc})") from exc
    return Instances(images=images, category_ids=category_ids, class_names=class_names)


def label_rows(record: ImageRecord, cat_index: Mapping[int, int], max_boxes: int) -> np.ndarray:
    """The ``(max_boxes, 5)`` float32 label of one image: ``[class, x1, y1, x2, y2]`` normalized to ``[0, 1]``, ``-1`` pad."""
    labels = -1.0 * np.ones((max_boxes, 5), dtype=np.float32)
    if record.height <= 0 or record.width <= 0:
        return labels
    for row, ann in enumerate(record.boxes[:max_boxes]):
        class_index = cat_index.get(ann.category_id)
        if class_index is None:
            continue
        # The loader's own conversion, called and not copied, so the two can never disagree about what a box is. The method is a staticmethod
        # (a test builds the real loader and compares every label row).
        box = COCO2017MultiTaskLoader._normalized_xyxy({"bbox": ann.bbox}, float(record.height), float(record.width))
        if box is None:
            continue
        labels[row, 0] = float(class_index)
        labels[row, 1:] = box
    return labels


def ground_truth_dict(records: Sequence[ImageRecord], instances: Instances) -> Dict[str, Any]:
    """The slim COCO ground-truth dataset of ``records``: every annotation of those images (crowd included), unchanged, and the categories."""
    return {
        "images": [{"id": r.image_id, "width": r.width, "height": r.height, "file_name": r.file_name} for r in records],
        "annotations": [{"id": a.id, "image_id": r.image_id, "category_id": a.category_id, "bbox": list(a.bbox), "area": a.area, "iscrowd": a.iscrowd}
                        for r in records for a in r.annotations],
        "categories": [{"id": cid, "name": name} for cid, name in zip(instances.category_ids, instances.class_names)],
    }


def build_coco(dataset: Mapping[str, Any]) -> COCO:
    """An indexed pycocotools ``COCO`` over an in-memory dataset (no file; ``createIndex`` prints, so its stdout is swallowed)."""
    coco = COCO()
    coco.dataset = dict(dataset)
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


# ---------------------------------------------------------------------------
# ONE stretch
# ---------------------------------------------------------------------------


def stretch_resize(image: Any, size: int) -> np.ndarray:
    """``image`` (a PIL image or a uint8 array) stretched onto a ``size`` x ``size`` square: uint8 ``(size, size, 3)``."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-002
    # ONE resize function for the cache, `predict` and the mAP inverse: PIL bilinear (antialiased), the loader's, bit for bit. The other COCO
    # builder resizes with `tf.image.resize` (no antialias), which differs by up to 85 grey levels (P3). Do NOT substitute it, do NOT letterbox
    # and do NOT crop: the inverse of the scorer (`stretch_inverse_boxes`) is `orig / size` per axis and a second geometry would be scored wrong.
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    return np.asarray(image.convert("RGB").resize((size, size), resample=Image.BILINEAR), dtype=np.uint8)


def load_stretched(path: str, size: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Read ``path`` and stretch it: ``(uint8 (size, size, 3), (original height, original width))``. A decode failure raises ``OSError``."""
    with Image.open(path) as image:
        width, height = image.size
        return stretch_resize(image, size), (height, width)


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------


def split_rows(n_train: int, n_test: int, seed: int, max_train_images: int, select_images: int,
               max_test_images: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(fit, select, test)`` row indices; exactly the requested counts, disjoint within the train rows (see the module contract)."""
    pool = max_train_images + select_images
    if max_train_images < 1 or select_images < 1:
        raise DetectionDataError(f"max_train_images ({max_train_images}) and select_images ({select_images}) must both be at least 1")
    if pool > n_train:
        raise DetectionDataError(
            f"max_train_images + select_images = {pool} asks for more than the {n_train} images of train2017")
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-043
    # `int(pool * fraction)` of `500 / 20500` is 500 at the real sizes, but a fraction of exactly `select / pool` can fall one short in floating
    # point at other sizes (a test sweeps 1 to 79 and three larger counts); half a row more cannot, and the selection rows are the first
    # `select_images` of the permutation whatever the fraction, so the real request still gets exactly the rows of `500 / 20500`. Do NOT pass
    # `select_images / pool` and do NOT recompute the counts from the fraction.
    fit, select, test = seeded_split_indices(n_train, n_test, seed, (select_images + 0.5) / pool, pool)
    if (len(fit), len(select)) != (max_train_images, select_images):
        raise DetectionDataError(f"the split gave {len(fit)} fit and {len(select)} selection rows, not {max_train_images} and {select_images}")
    if max_test_images is not None:
        test = test[:max_test_images]
    return fit, select, test


# ---------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------


def _count(name: str, value: Any, *, at_least: int) -> int:
    """``value`` as an ``int`` of at least ``at_least``; a ``bool`` and anything that is not an ``int`` are refused."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < at_least:
        raise ValueError(f"{name} must be at least {at_least}, got {value}")
    return int(value)


def _json_path(root: str, split: str) -> str:
    return os.path.join(root, "annotations", f"instances_{split}2017.json")


def _refuse_a_git_tree(cache_dir: str) -> None:
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-003
    # The cache (7.8 GB) is derived data: it lives under `/media/arxwn/data0_4tb/derived`, never inside a git tree (a `.git` entry in the path or
    # in any parent: a checkout and a worktree both have one) and never on `data_fast`. The builder never deletes anything it did not write and
    # never rewrites a file that exists: an interrupted build resumes, a finished one is a no-op. Do NOT add a cleanup or an overwrite flag.
    probe = os.path.realpath(os.path.expanduser(cache_dir))
    while True:
        if os.path.exists(os.path.join(probe, ".git")):
            raise DetectionDataError(
                f"cache_dir {cache_dir!r} is inside a git tree ({probe}): a dataset cache is derived data and lives outside the repository, "
                f"for example under {DEFAULT_CACHE_DIR}")
        parent = os.path.dirname(probe)
        if parent == probe:
            return
        probe = parent


def _inputs(root: str, image_size: int, seed: int, max_train_images: int, select_images: int, max_test_images: Optional[int],
            max_boxes: int) -> Dict[str, Any]:
    _count("image_size", image_size, at_least=1)
    _count("seed", seed, at_least=0)
    _count("max_train_images", max_train_images, at_least=1)
    _count("select_images", select_images, at_least=1)
    _count("max_boxes", max_boxes, at_least=1)
    if max_test_images is not None:
        _count("max_test_images", max_test_images, at_least=1)
    sources = {}
    for split in ("train", "val"):
        path = _json_path(root, split)
        try:
            stat = os.stat(path)
        except FileNotFoundError as exc:
            raise DetectionDataError(
                f"{path} does not exist: data.root must be a COCO 2017 directory holding annotations/instances_train2017.json and "
                "annotations/instances_val2017.json (and the train2017 and val2017 image directories)") from exc
        sources[split] = [int(stat.st_size), int(stat.st_mtime_ns)]
    return {"format": FORMAT_VERSION, "resize": RESIZE_NAME, "image_size": int(image_size), "seed": int(seed),
            "max_train_images": int(max_train_images), "select_images": int(select_images),
            "max_test_images": None if max_test_images is None else int(max_test_images), "max_boxes": int(max_boxes), "sources": sources}


def _digest_of(inputs: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest()


def _directory(cache_dir: str, image_size: int, digest: str) -> str:
    return os.path.join(cache_dir, f"coco{image_size}_{digest[:16]}")


def cache_digest(*, root: str, image_size: int, seed: int, max_train_images: int, select_images: int, max_test_images: Optional[int],
                 max_boxes: int, cache_dir: Optional[str] = None) -> str:
    """The sha256 hex of the inputs of a cache. ``cache_dir`` is accepted so one request mapping serves every function; it is not an input."""
    return _digest_of(_inputs(root, image_size, seed, max_train_images, select_images, max_test_images, max_boxes))


@dataclass(frozen=True)
class CacheInfo:
    """A complete cache that matches a request: its directory, its digest, its ``meta.json`` and the inputs the request hashed."""

    path: str
    digest: str
    meta: Dict[str, Any]
    inputs: Dict[str, Any]


def _expected_files() -> List[str]:
    names = [f"{split}_{kind}.npy" for split in SPLITS for kind in _KINDS]
    return names + [f"{split}_gt.json" for split in _GT_SPLITS] + [_META]


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        try:
            return json.load(handle)
        except json.JSONDecodeError as exc:
            raise DetectionDataError(f"cannot read {path}: corrupted JSON ({exc})") from exc


#: Images per second of the slower of the two real cold builds of this task's cache from the rotating disk (719.47 s and 698.95 s for the 25,500 images of the default request: 35.4 and 36.5; the
#: data probe's 45.3 was a projection from 2,000 images and the builds ran 28 and 24 percent longer).
_COLD_BUILD_IMAGES_PER_SECOND = 35.4


def _cold_build_phrase(root: str, max_train_images: int, select_images: int, max_test_images: Optional[int]) -> str:
    """The sentence part that says how long a cache of THIS request takes to build: its image count (fit, selection and test, derived from the request) over the measured cold rate."""
    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-088
    # The image count is DERIVED from the request (fit + selection + the test split) and the rate is the measured one of the two real builds: the message once typed "about 10 minutes
    # for 20,500 images" for a cache of 25,500, and the data probe's 45.3 images per second was a projection that the real builds ran 28 and 24 percent longer than. Do NOT type a count
    # or a time here again, and do NOT leave the test split out of the count (the cache holds it).
    n_test = max_test_images if max_test_images is not None else len(read_instances(_json_path(root, "val")).images)
    images = max_train_images + select_images + n_test
    seconds = images / _COLD_BUILD_IMAGES_PER_SECOND
    took = f"about {round(seconds / 60)} minutes" if seconds >= 90 else f"about {max(1, round(seconds))} seconds"
    return f"for {images:,} images a cold build takes {took} at the 35 to 36 images per second measured on the rotating disk it was built from"


def check_cache(*, root: str, cache_dir: str, image_size: int, seed: int, max_train_images: int, select_images: int,
                max_test_images: Optional[int], max_boxes: int) -> CacheInfo:
    """The complete cache of this request, or a refusal that says what to do; reads no image."""
    _refuse_a_git_tree(cache_dir)
    inputs = _inputs(root, image_size, seed, max_train_images, select_images, max_test_images, max_boxes)
    digest = _digest_of(inputs)
    path = _directory(cache_dir, image_size, digest)
    if not os.path.isdir(path):
        # DECISION plan-2026-11-29T183107-d5e5ea4c/D-052
        # Only a directory named like a cache of this layout (`coco<size>_<16 hex digits>`) is listed: the derived-data area also holds other datasets
        # (`coco_instances_things80`) and development caches, and naming them as "built for other requests" sends the user after the wrong directory.
        others = sorted(n for n in os.listdir(cache_dir) if re.fullmatch(r"coco\d+_[0-9a-f]{16}", n) and os.path.isdir(os.path.join(cache_dir, n))) \
            if os.path.isdir(cache_dir) else []
        found = f"; the caches there were built for other requests: {', '.join(others)}" if others else ""
        raise DetectionDataError(
            f"no cache for this request at {path}{found}. Build it once with train.common.detection_data.build_cache(...) "
            f"({_cold_build_phrase(root, max_train_images, select_images, max_test_images)}); the task never builds one inside a run")
    marker_path = os.path.join(path, _MARKER)
    if not os.path.isfile(marker_path):
        raise DetectionDataError(f"the cache {path} is incomplete (no {_MARKER}, which is written last): finish it with build_cache(...)")
    marker, meta = _read_json(marker_path), _read_json(os.path.join(path, _META)) if os.path.isfile(os.path.join(path, _META)) else {}
    if marker.get("digest") != digest or meta.get("digest") != digest:
        built = meta.get("inputs", {})
        differs = sorted(k for k in set(inputs) | set(built) if inputs.get(k) != built.get(k)) or ["digest"]
        raise DetectionDataError(
            f"the cache {path} was built for another request and differs in: {', '.join(differs)}; it is not read "
            "(build the cache this request names with build_cache(...))")
    for name, size in sorted(marker.get("files", {}).items()):
        file_path = os.path.join(path, name)
        if not os.path.isfile(file_path):
            raise DetectionDataError(f"the cache {path} is missing {name}")
        if os.stat(file_path).st_size != size:
            raise DetectionDataError(f"the cache file {file_path} has {os.stat(file_path).st_size} bytes, {_MARKER} says {size}: it is damaged")
    missing = [n for n in _expected_files() if n not in marker.get("files", {})]
    if missing:
        raise DetectionDataError(f"the cache {path} does not list {', '.join(missing)} in {_MARKER}")
    return CacheInfo(path=path, digest=digest, meta=meta, inputs=inputs)


def _fsync(path: str) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _save_npy(path: str, array: np.ndarray) -> None:
    partial = path + ".partial"
    with open(partial, "wb") as handle:
        np.save(handle, array)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def _save_json(path: str, document: Any) -> None:
    partial = path + ".partial"
    with open(partial, "w", encoding="utf-8") as handle:
        json.dump(document, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial, path)


def _read_image(path: str, record: ImageRecord, size: int) -> np.ndarray:
    try:
        pixels, (height, width) = load_stretched(path, size)
    except OSError as exc:
        raise DetectionDataError(f"cannot read the image {path}: {exc}") from exc
    if (height, width) != (record.height, record.width):
        raise DetectionDataError(f"{path} is {width} x {height} pixels but the json says {record.width} x {record.height}: the boxes would be mapped wrongly")
    return pixels


def _write_split(directory: str, name: str, records: Sequence[ImageRecord], images_dir: str, instances: Instances, image_size: int,
                 max_boxes: int, workers: int) -> None:
    final = os.path.join(directory, f"{name}_images.npy")
    count = len(records)
    if not os.path.exists(final):
        partial = final + ".partial"
        pixels = np.lib.format.open_memmap(partial, mode="w+", dtype=np.uint8, shape=(count, image_size, image_size, 3))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, count, _CHUNK):
                chunk = records[start:start + _CHUNK]
                paths = [os.path.join(images_dir, r.file_name) for r in chunk]
                for offset, image in enumerate(pool.map(lambda pair: _read_image(pair[0], pair[1], image_size), zip(paths, chunk))):
                    pixels[start + offset] = image
                logger.info("detection cache %s: %d of %d images", name, start + len(chunk), count)
        pixels.flush()
        del pixels
        _fsync(partial)
        os.replace(partial, final)
    if not os.path.exists(os.path.join(directory, f"{name}_labels.npy")):
        _save_npy(os.path.join(directory, f"{name}_labels.npy"), np.stack([label_rows(r, instances.cat_index, max_boxes) for r in records]))
    if not os.path.exists(os.path.join(directory, f"{name}_ids.npy")):
        _save_npy(os.path.join(directory, f"{name}_ids.npy"), np.array([r.image_id for r in records], dtype=np.int64))
    if not os.path.exists(os.path.join(directory, f"{name}_sizes.npy")):
        _save_npy(os.path.join(directory, f"{name}_sizes.npy"), np.array([[r.height, r.width] for r in records], dtype=np.int64))
    if name in _GT_SPLITS and not os.path.exists(os.path.join(directory, f"{name}_gt.json")):
        _save_json(os.path.join(directory, f"{name}_gt.json"), ground_truth_dict(records, instances))


def build_cache(*, root: str, cache_dir: str, image_size: int, seed: int, max_train_images: int, select_images: int,
                max_test_images: Optional[int], max_boxes: int, workers: Optional[int] = None) -> str:
    """Build (or finish, or accept) the cache of a request and return its directory; see the module contract."""
    _refuse_a_git_tree(cache_dir)
    inputs = _inputs(root, image_size, seed, max_train_images, select_images, max_test_images, max_boxes)
    digest = _digest_of(inputs)
    path = _directory(cache_dir, image_size, digest)
    if os.path.isfile(os.path.join(path, _MARKER)):
        return check_cache(root=root, cache_dir=cache_dir, image_size=image_size, seed=seed, max_train_images=max_train_images,
                           select_images=select_images, max_test_images=max_test_images, max_boxes=max_boxes).path
    train = read_instances(_json_path(root, "train"))
    val = read_instances(_json_path(root, "val"))
    shared = {r.image_id for r in train.images} & {r.image_id for r in val.images}
    if shared:
        raise DetectionDataError(f"{len(shared)} image ids are in both train2017 and val2017 (first {min(shared)}): the splits must be disjoint")
    if train.category_ids != val.category_ids or train.class_names != val.class_names:
        raise DetectionDataError("train2017 and val2017 do not carry the same categories")
    fit_rows, select_rows, test_rows = split_rows(len(train.images), len(val.images), seed, max_train_images, select_images, max_test_images)
    chosen = {"fit": [train.images[i] for i in fit_rows], "select": [train.images[i] for i in select_rows], "test": [val.images[i] for i in test_rows]}
    instances = {"fit": train, "select": train, "test": val}
    images_dir = {"fit": os.path.join(root, "train2017"), "select": os.path.join(root, "train2017"), "test": os.path.join(root, "val2017")}
    os.makedirs(path, exist_ok=True)
    threads = workers if workers is not None else min(12, os.cpu_count() or 1)
    logger.info("detection cache: building %s (%d fit, %d select, %d test images at %d px, %d workers)", path, len(chosen["fit"]),
                len(chosen["select"]), len(chosen["test"]), image_size, threads)
    for name in SPLITS:
        _write_split(path, name, chosen[name], images_dir[name], instances[name], image_size, max_boxes, threads)
    if not os.path.exists(os.path.join(path, _META)):
        _save_json(os.path.join(path, _META), {
            "format_version": FORMAT_VERSION, "digest": digest, "inputs": inputs, "image_size": image_size, "resize": RESIZE_NAME,
            "counts": {name: len(chosen[name]) for name in SPLITS}, "max_boxes": max_boxes, "category_ids": list(train.category_ids),
            "class_names": list(train.class_names), "images_in_train_json": len(train.images), "images_in_val_json": len(val.images)})
    _save_json(os.path.join(path, _MARKER), {"digest": digest, "files": {n: os.stat(os.path.join(path, n)).st_size for n in _expected_files()}})
    _fsync(path)
    logger.info("detection cache: %s is complete", path)
    return path


# ---------------------------------------------------------------------------
# The streams
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _permutation(key: int, epoch: int, n: int) -> np.ndarray:
    return np.random.default_rng([key, epoch]).permutation(n)


_PERMUTATION_LOCK = threading.Lock()


def mirror_labels(labels: "tf.Tensor") -> "tf.Tensor":
    """The labels ``(..., max_boxes, 5)`` of horizontally flipped images: ``x1, x2 -> 1 - x2, 1 - x1``; a pad row (class below 0) is untouched."""
    valid = labels[..., 0] >= 0.0
    mirrored = tf.stack([labels[..., 0], 1.0 - labels[..., 3], labels[..., 2], 1.0 - labels[..., 1], labels[..., 4]], axis=-1)
    return tf.where(valid[..., None], mirrored, labels)


def _train_stream(images: np.ndarray, labels: np.ndarray, key: int, batch_size: int) -> "tf.data.Dataset":
    n, size, boxes = int(images.shape[0]), int(images.shape[1]), int(labels.shape[1])

    def take(counter: Any) -> Tuple[np.ndarray, np.ndarray]:
        c = int(counter)
        with _PERMUTATION_LOCK:
            row = int(_permutation(key, c // n, n)[c % n])
        return np.ascontiguousarray(images[row]), labels[row].copy()

    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-030
    # Element `c` of the stream is row `default_rng([key, c // n]).permutation(n)[c % n]` flipped iff `stateless_uniform([], seed=[key, c]) < 0.5`,
    # with `key = derive_stream_seed(seed, completed_steps)`: the same (key, c) is the same element in any process and a resume (another key) does
    # not replay the fresh run. Do NOT use `tf.random.uniform`, `tf.image.random_flip_left_right` or `shuffle` (they follow the process's global
    # seed and a resumed run would see another stream per process), do NOT flip the image without `mirror_labels` (the boxes would leave
    # their objects), and do NOT read the cache with `from_tensor_slices` (a copy at 3.2 times its size). P4 measured 1,176 img/s from a memmap
    # and a clean exit after an explicit teardown, so there is no bounded generator.
    def body(counter: "tf.Tensor") -> Tuple["tf.Tensor", "tf.Tensor"]:
        image, label = tf.numpy_function(take, [counter], [tf.uint8, tf.float32])
        image.set_shape((size, size, 3))
        label.set_shape((boxes, 5))
        draw = tf.random.stateless_uniform([], seed=tf.stack([tf.constant(key, tf.int64), counter]), dtype=tf.float32)
        flip = draw < 0.5
        image = tf.where(flip, image[:, ::-1, :], image)
        label = tf.where(flip, mirror_labels(label), label)
        return tf.cast(image, tf.float32) * PIXEL_SCALE, label

    ds = tf.data.Dataset.range(tf.int64.max).map(body, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return ds.batch(batch_size, drop_remainder=True).prefetch(2)


def _ordered_stream(images: np.ndarray, labels: np.ndarray, batch_size: int) -> "tf.data.Dataset":
    n, size, boxes = int(images.shape[0]), int(images.shape[1]), int(labels.shape[1])

    def take(index: Any) -> Tuple[np.ndarray, np.ndarray]:
        row = int(index)
        return np.ascontiguousarray(images[row]), labels[row].copy()

    def body(index: "tf.Tensor") -> Tuple["tf.Tensor", "tf.Tensor"]:
        image, label = tf.numpy_function(take, [index], [tf.uint8, tf.float32])
        image.set_shape((size, size, 3))
        label.set_shape((boxes, 5))
        return tf.cast(image, tf.float32) * PIXEL_SCALE, label

    return tf.data.Dataset.range(n).map(body, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True).batch(batch_size)


@dataclass(frozen=True, eq=False)
class DetectionBatches:
    """What the ``object_detection`` task consumes (see the module contract for every field)."""

    train_ds: "tf.data.Dataset"
    select_ds: "tf.data.Dataset"
    test_ds: "tf.data.Dataset"
    steps_per_epoch: int
    val_steps: int
    test_steps: int
    n_train: int
    n_select: int
    n_test: int
    input_shape: Tuple[int, int, int]
    num_classes: int
    class_names: Tuple[str, ...]
    idx_to_cat_id: Dict[int, int]
    select_ids: np.ndarray
    select_sizes: np.ndarray
    test_ids: np.ndarray
    test_sizes: np.ndarray
    select_gt: Any
    test_gt: Any
    cache_path: str
    cache_digest: str
    selection_split: str
    test_split: str
    seed: int
    stream_seed: int
    request: Mapping[str, Any] = field(repr=False)

    def with_stream(self, completed_steps: int) -> "DetectionBatches":
        """This request on the train stream of ``derive_stream_seed(seed, completed_steps)``."""
        # `None` is refused here because `derive_stream_seed` reads it as "a fresh run" and would hand back the fresh stream, the replay of epoch
        # 0 that a resume exists to avoid.
        if completed_steps is None:
            raise TypeError("completed_steps must be an int, got None: a resume asks for a stream by the steps it completed")
        return load_detection_batches(**{**self.request, "stream_seed": derive_stream_seed(self.seed, completed_steps)})


def load_detection_batches(*, root: str, cache_dir: str, image_size: int, seed: int, max_train_images: int, select_images: int,
                           max_test_images: Optional[int], max_boxes: int, batch_size: int, eval_batch_size: int,
                           stream_seed: Optional[int]) -> DetectionBatches:
    """The three detection pipelines of a cache; see the module contract."""
    request: Dict[str, Any] = dict(
        root=root, cache_dir=cache_dir, image_size=image_size, seed=seed, max_train_images=max_train_images, select_images=select_images,
        max_test_images=max_test_images, max_boxes=max_boxes, batch_size=batch_size, eval_batch_size=eval_batch_size, stream_seed=stream_seed)
    # `derive_stream_seed(x)` with no step count is `x` itself, after the check that it is an int and not a bool.
    seed = derive_stream_seed(seed)
    stream = seed if stream_seed is None else derive_stream_seed(stream_seed)
    batch_size = _count("batch_size", batch_size, at_least=1)
    eval_batch_size = _count("eval_batch_size", eval_batch_size, at_least=1)
    info = check_cache(root=root, cache_dir=cache_dir, image_size=image_size, seed=seed, max_train_images=max_train_images,
                       select_images=select_images, max_test_images=max_test_images, max_boxes=max_boxes)
    counts = info.meta["counts"]
    if batch_size > counts["fit"]:
        raise ValueError(f"batch_size {batch_size} is larger than the {counts['fit']} fit images: the stream has no whole batch")

    def array(split: str, kind: str, mmap: bool = False) -> np.ndarray:
        return np.load(os.path.join(info.path, f"{split}_{kind}.npy"), mmap_mode="r" if mmap else None)

    # DECISION plan-2026-11-29T183107-d5e5ea4c/D-044
    # The selection and test streams (and the ground truth that scores them) are a function of the SPLIT seed alone: they never see `stream`.
    # A resume moves the stream seed, so a selection stream keyed on it would change the rows under the weights (the same weights would score
    # another val_loss and another mAP after a kill). They are not shuffled either: the scorer reads image ids BY POSITION from the stream, so
    # the order of the stream is the order of the ground truth. Do NOT key them on `stream` and do NOT shuffle them.
    train_ds = _train_stream(array("fit", "images", True), array("fit", "labels"), stream, batch_size)
    select_ds = _ordered_stream(array("select", "images", True), array("select", "labels"), eval_batch_size)
    test_ds = _ordered_stream(array("test", "images", True), array("test", "labels"), eval_batch_size)
    val_steps = -(-counts["select"] // eval_batch_size)
    test_steps = -(-counts["test"] // eval_batch_size)
    states_its_length("select_ds", select_ds, val_steps)
    states_its_length("test_ds", test_ds, test_steps)
    ground_truth = {split: build_coco(_read_json(os.path.join(info.path, f"{split}_gt.json"))) for split in _GT_SPLITS}
    capped = info.inputs["max_test_images"]
    total_val = info.meta["images_in_val_json"]
    return DetectionBatches(
        train_ds=train_ds, select_ds=select_ds, test_ds=test_ds,
        steps_per_epoch=counts["fit"] // batch_size, val_steps=val_steps, test_steps=test_steps,
        n_train=counts["fit"], n_select=counts["select"], n_test=counts["test"],
        input_shape=(image_size, image_size, 3), num_classes=len(info.meta["class_names"]),
        class_names=tuple(info.meta["class_names"]), idx_to_cat_id={i: int(c) for i, c in enumerate(info.meta["category_ids"])},
        select_ids=array("select", "ids"), select_sizes=array("select", "sizes"), test_ids=array("test", "ids"), test_sizes=array("test", "sizes"),
        select_gt=ground_truth["select"], test_gt=ground_truth["test"], cache_path=info.path, cache_digest=info.digest,
        selection_split=(f"{counts['select']} images of train2017 held out by a seeded permutation (seed {seed}), disjoint from the "
                         f"{counts['fit']} fit images"),
        test_split=(f"val2017, all {counts['test']} images" if capped is None else f"val2017, {counts['test']} of {total_val} images (a development cap)"),
        seed=seed, stream_seed=stream, request=request)
