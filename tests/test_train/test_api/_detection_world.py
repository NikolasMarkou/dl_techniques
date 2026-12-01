"""The shared pieces of the ``object_detection`` tests; no ``test_`` prefix, so pytest does not collect it.

The detection task is tested on a tiny COCO-layout world that a CPU writes in a second and that no test ever replaces with the real
COCO (the tests never read it): an image directory plus an ``instances_<split>.json`` per split, in the layout of the real
``COCO_2017`` copy (``annotations/instances_train2017.json``, ``train2017/*.jpg``, ``val2017/*.jpg``).

The world holds what the real data holds and what each guard of the data layer needs to see:

- 20 train2017 images and 6 val2017 images, non-square (every one a different height and width), ids that are neither contiguous nor
  shared between the two splits, 5 classes under the non-contiguous category ids 1, 3, 18, 44 and 90 (the real ones have gaps too);
- an image with no annotation at all, an image with a crowd region and nothing else, an image with more boxes than ``MAX_BOXES``, an image
  whose first annotation is degenerate (zero width) and another box overhangs the right edge, an image that is grey (JPEG mode ``L``);
- crowd regions beside ordinary boxes (a crowd region is ground truth only, never trained on).

Interface contract
------------------
``SIZE`` / ``MAX_BOXES`` / ``N_FIT`` / ``N_SELECT`` / ``SEED`` / ``CATEGORY_IDS`` / ``CLASS_NAMES``
    The cache size in pixels, the label rows per image, the fit and selection counts of the request the tests build (a pool of 16 of the
    20 train images), the split seed, the COCO category ids and their names.
``write_world(root)``
    Writes the world under ``root`` (a ``pathlib.Path``) and returns a :class:`World`. Writes nothing outside ``root``.
``World``
    ``root``, ``train_ids`` / ``val_ids`` (sorted), ``sizes`` ``{image id: (height, width)}``, ``annotations`` ``{image id: [dict]}`` (the dicts
    written to the json, crowd ones included, in file order), ``paths`` ``{image id: image file}`` and the two json paths.
``request(world, cache_dir, **changes)``
    :return: the keyword arguments of ``build_cache`` / ``check_cache`` for the world (``changes`` override any).

The task world (step 6): the same world read through the request the task itself builds, at a size a model can take.
``TASK_SIZE`` / ``TASK_BATCH`` / ``TASK_EPOCHS`` / ``CLAIM_LEAVES``
    The smallest side ``yolo12/n`` builds at (64), the batch a test run trains at (4: the recipe's 64 is more than the 12 fit images), the epochs of a tiny run, and
    what the claim of a run directory writes (all a run refused after the claim leaves behind).
``task_data(world, cache_dir, **changes)`` / ``task_request(world, cache_dir, out, **changes)``
    The ``data`` group and the whole mapping of a tiny run of ``yolo12/n``; a dotted key in ``changes`` adjusts a group.
``built_cache(world, cache_dir)`` / ``built_data(world, cache_dir)``
    Build the cache of the task's request (``train.api.detection_args.cache_request``, so what is built is what a run opens) and return its request / the
    ``DetectionBatches`` over it.
``patch_the_recipe(patch, margin=-1.0, floor=0, batch=TASK_BATCH, variant="n")``
    Patch the production tables to what a fixture can show (a batch of 4, a margin and a floor for 5 classes) on ``patch``, a ``MonkeyPatch``.
``encode_detections(detections, size, num_classes)`` / ``truth_detections(data)`` / ``StubForward(data, outputs)``
    A raw head output whose decode gives the detections, the ground truth of a split as detections, and a ``forward(x)`` that answers each selection image with a
    stored head output: what a test uses to say exactly what a model emits.

Fixtures and readers shared by the test modules (a module imports them: ``from ._detection_world import world, cache_dir  # noqa: F401``):
``world`` / ``cache_dir`` (module scope)
    The :class:`World` written under a fresh directory, and an empty directory for a cache (the data layer's tests build their own cache in it).
``task_world`` (module scope; a task test imports it ``as world``)
    :return: ``SimpleNamespace(coco=<World>, root, cache)`` with the cache of the task's request already built.
``recipe(monkeypatch, registered)``
    The production tables patched as the tiny world needs them (needs the ``registered`` fixture of the requesting module). A test patches a row, never a knob.
``request_of(world, out, **changes)`` / ``rows(out, name="training_log.csv")``
    :return: the task's request mapping over a ``task_world``; the rows of a run's CSV log as dicts of strings.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from PIL import Image

SIZE = 32
MAX_BOXES = 6
N_FIT = 12
N_SELECT = 4
SEED = 42
CATEGORY_IDS = (1, 3, 18, 44, 90)
CLASS_NAMES = ("person", "car", "dog", "cup", "toothbrush")
TRAIN_IMAGES = 20
VAL_IMAGES = 6

#: Which fixture image carries which edge case (an index into the sorted train ids).
EMPTY, CROWD_ONLY, TOO_MANY, DEGENERATE_AND_OVERHANG, GREY = 0, 1, 2, 3, 5
BOXES_OF_THE_TOO_MANY_IMAGE = 8


@dataclass(frozen=True)
class World:
    root: Path
    train_ids: Tuple[int, ...]
    val_ids: Tuple[int, ...]
    sizes: Dict[int, Tuple[int, int]]
    annotations: Dict[int, List[Dict[str, Any]]]
    paths: Dict[int, Path]
    train_json: Path
    val_json: Path


def _picture(rng: np.random.Generator, height: int, width: int, grey: bool) -> Image.Image:
    """A picture whose left and right halves differ (so a mirror is visible) and that no other picture of the world equals."""
    coarse = rng.integers(0, 256, size=(height // 4 + 1, width // 4 + 1, 3), dtype=np.uint8)
    picture = Image.fromarray(coarse).resize((width, height), resample=Image.NEAREST)
    ramp = np.linspace(0, 255, width, dtype=np.uint8)[None, :, None]
    array = (np.asarray(picture, dtype=np.uint16) // 2 + ramp.astype(np.uint16) // 2).astype(np.uint8)
    image = Image.fromarray(array)
    return image.convert("L") if grey else image


def _boxes(rng: np.random.Generator, count: int, height: int, width: int, first_class: int, next_id: List[int], image_id: int) -> List[Dict[str, Any]]:
    out = []
    for k in range(count):
        w = round(float(rng.uniform(0.12, 0.4)) * width, 1)
        h = round(float(rng.uniform(0.12, 0.4)) * height, 1)
        x = round(float(rng.uniform(0.0, 0.55)) * width, 1)
        y = round(float(rng.uniform(0.0, 0.55)) * height, 1)
        out.append({"id": next_id[0], "image_id": image_id, "category_id": CATEGORY_IDS[(first_class + k) % len(CATEGORY_IDS)],
                    "bbox": [x, y, w, h], "area": round(w * h, 2), "iscrowd": 0, "segmentation": [[x, y, x + w, y, x + w, y + h]]})
        next_id[0] += 1
    return out


def _crowd(image_id: int, height: int, width: int, next_id: List[int]) -> Dict[str, Any]:
    box = [round(0.5 * width, 1), round(0.5 * height, 1), round(0.4 * width, 1), round(0.4 * height, 1)]
    ann = {"id": next_id[0], "image_id": image_id, "category_id": CATEGORY_IDS[0], "bbox": box, "area": round(box[2] * box[3], 2), "iscrowd": 1,
           "segmentation": {"counts": [0, 1], "size": [height, width]}}
    next_id[0] += 1
    return ann


def _write_split(root: Path, split: str, ids: List[int], seed: int, special: bool, next_id: List[int]) -> Tuple[Dict[int, Tuple[int, int]], Dict[int, List[Dict[str, Any]]], Dict[int, Path]]:
    rng = np.random.default_rng(seed)
    images_dir = root / f"{split}2017"
    images_dir.mkdir(parents=True, exist_ok=True)
    sizes: Dict[int, Tuple[int, int]] = {}
    annotations: Dict[int, List[Dict[str, Any]]] = {}
    paths: Dict[int, Path] = {}
    records = []
    for index, image_id in enumerate(ids):
        height, width = 40 + 6 * (index % 7), 52 + 9 * ((index * 3) % 8)  # always non-square: a stretch is visible on both axes
        if height == width:
            width += 3
        grey = special and index == GREY
        name = f"{image_id:012d}.jpg"
        _picture(rng, height, width, grey).save(images_dir / name, quality=90)
        anns: List[Dict[str, Any]] = []
        if index == EMPTY:
            pass
        elif special and index == CROWD_ONLY:
            anns = [_crowd(image_id, height, width, next_id)]
        elif special and index == TOO_MANY:
            anns = _boxes(rng, BOXES_OF_THE_TOO_MANY_IMAGE, height, width, index, next_id, image_id)
        elif special and index == DEGENERATE_AND_OVERHANG:
            anns = _boxes(rng, 3, height, width, index, next_id, image_id)
            anns[0]["bbox"] = [5.0, 5.0, 0.0, 9.0]  # zero width: dropped by the loader's rule, its row stays a pad row
            anns[0]["area"] = 0.0
            anns[2]["bbox"] = [round(0.8 * width, 1), 4.0, round(0.5 * width, 1), 10.0]  # overhangs the right edge: clipped, not dropped
            anns[2]["area"] = round(anns[2]["bbox"][2] * 10.0, 2)
        else:
            anns = _boxes(rng, 1 + index % 4, height, width, index, next_id, image_id)
            if index % 3 == 1:
                anns.append(_crowd(image_id, height, width, next_id))
        sizes[image_id] = (height, width)
        annotations[image_id] = anns
        paths[image_id] = images_dir / name
        records.append({"id": image_id, "file_name": name, "height": height, "width": width})
    flat = [ann for image_id in ids for ann in annotations[image_id]]
    document = {"info": {"description": "synthetic"}, "licenses": [], "images": records, "annotations": flat,
                "categories": [{"id": cid, "name": name, "supercategory": "thing"} for cid, name in zip(CATEGORY_IDS, CLASS_NAMES)]}
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "annotations" / f"instances_{split}2017.json").write_text(json.dumps(document), encoding="utf-8")
    return sizes, annotations, paths


def write_world(root: Path) -> World:
    train_ids = sorted(1000 + 7 * i for i in range(TRAIN_IMAGES))
    val_ids = sorted(5000 + 11 * i for i in range(VAL_IMAGES))
    next_id = [1]
    sizes, annotations, paths = _write_split(root, "train", train_ids, 11, True, next_id)
    val_sizes, val_annotations, val_paths = _write_split(root, "val", val_ids, 12, False, next_id)
    sizes.update(val_sizes)
    annotations.update(val_annotations)
    paths.update(val_paths)
    return World(root=root, train_ids=tuple(train_ids), val_ids=tuple(val_ids), sizes=sizes, annotations=annotations, paths=paths,
                 train_json=root / "annotations" / "instances_train2017.json", val_json=root / "annotations" / "instances_val2017.json")


def request(world: World, cache_dir: Path, **changes: Any) -> Dict[str, Any]:
    asked: Dict[str, Any] = dict(root=str(world.root), cache_dir=str(cache_dir), image_size=SIZE, seed=SEED,
                                 max_train_images=N_FIT, select_images=N_SELECT, max_test_images=None, max_boxes=MAX_BOXES)
    asked.update(changes)
    return asked


# ---------------------------------------------------------------------
# The task world (step 6): the same world, read through the request the task itself builds, at a size a model can take
# ---------------------------------------------------------------------

#: The smallest side a ``yolo12`` model builds at (a 32 px model fails inside the area attention), the batch a test run trains at (the recipe's 64 would be
#: more than the 12 fit images of the world), and the epochs of a tiny run.
TASK_SIZE = 64
TASK_BATCH = 4
TASK_EPOCHS = 2
#: What the claim of a run directory writes, and so all a run refused after the claim leaves behind.
CLAIM_LEAVES = ("config.json", "config_requested.json", "run.lock", "run.log")


def task_data(world: World, cache_dir: Path, **changes: Any) -> Dict[str, Any]:
    """The ``data`` group of a request on the world: the root, the cache directory and the two counts the world's cache was built for."""
    asked: Dict[str, Any] = {"dataset": "coco", "root": str(world.root), "cache_dir": str(cache_dir), "max_train_images": N_FIT, "select_images": N_SELECT}
    asked.update(changes)
    return asked


def built_cache(world: World, cache_dir: Path, size: int = TASK_SIZE, seed: int = SEED) -> Dict[str, Any]:
    """Build the cache of the task's request at ``size`` and return the request (the one ``cache_request`` makes, so what is built is what a run opens)."""
    from train.api.detection_args import DetectionData, cache_request
    from train.common import detection_data

    asked = cache_request(DetectionData(**task_data(world, cache_dir)), size, seed)
    detection_data.build_cache(**asked)
    return asked


def built_data(world: World, cache_dir: Path, batch_size: int = TASK_BATCH, eval_batch_size: int = 50) -> Any:
    """``load_detection_batches`` of the task's request at the task size (the cache is built when absent)."""
    from train.common import detection_data

    return detection_data.load_detection_batches(**built_cache(world, cache_dir), batch_size=batch_size, eval_batch_size=eval_batch_size, stream_seed=None)


def task_request(world: World, cache_dir: Path, out: Any, **changes: Any) -> Dict[str, Any]:
    """The mapping of a tiny run of ``yolo12/n``; a dotted key in ``changes`` adjusts a group."""
    from ._resume_protocol import merge_changes

    asked: Dict[str, Any] = {
        "out": str(out), "model": "yolo12/n", "data": task_data(world, cache_dir), "epochs": TASK_EPOCHS, "batch_size": TASK_BATCH,
        "transform_args": {"image_size": TASK_SIZE}, "analysis_args": {"model_analysis": False, "figures": False},
    }
    return merge_changes(asked, changes)


def patch_the_recipe(patch: Any, *, margin: float = -1.0, floor: int = 0, batch: int = TASK_BATCH, variant: str = "n") -> None:
    """Make the production tables fit the world: the recipe's batch of 64 is more than the world's 12 fit images, and the measured margin and floor
    are for 80 classes (a fixture has 5). A test patches a table row for a fixture, never a production knob (the plan's rule)."""
    from train.api import detection_models

    patch.setattr(detection_models, "BATCH_SIZE", batch)
    patch.setitem(detection_models.RECIPE, "batch_size", batch)
    row = detection_models.MARGIN_ROWS[variant]
    patch.setitem(detection_models.MARGIN_ROWS, variant, row._replace(margin=margin, floor=floor))


def encode_detections(detections: Any, size: int, num_classes: int, reg_max: int = 16) -> Any:
    """One image's raw head output ``(anchors, 4 * reg_max + classes)`` whose decode gives ``detections``, each ``(x1, y1, x2, y2, class, score)`` in pixels of
    the ``size`` square (a two-bin DFL, exact; a box needs four anchors' room, so one narrower than 4 px or too long for the range is skipped)."""
    import math

    from dl_techniques.utils.yolo_decode import make_anchors_np

    anchors, strides = make_anchors_np((size, size), (8, 16, 32))
    out = np.zeros((len(anchors), 4 * reg_max + num_classes), np.float32)
    out[:, 4 * reg_max:] = -20.0
    used: set = set()
    for x1, y1, x2, y2, cls, score in detections:
        if min(x2 - x1, y2 - y1) < 4:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        for stride in (8, 16, 32):
            level = np.where(strides[:, 0] == stride)[0]
            order = level[np.argsort(np.hypot(anchors[level, 0] - cx, anchors[level, 1] - cy))[:6]]
            placed = False
            for a in order:
                if int(a) in used:
                    continue
                ax, ay = anchors[a]
                dist = (ax - x1, ay - y1, x2 - ax, y2 - ay)
                if min(dist) < 0 or max(dist) / stride >= reg_max - 1:
                    continue
                for k, value in enumerate(dist):
                    unit = value / stride
                    low = int(math.floor(unit))
                    logits = np.full(reg_max, -30.0, np.float32)
                    logits[low] = math.log(max(1.0 - (unit - low), 1e-30))
                    if unit - low > 0:
                        logits[low + 1] = math.log(unit - low)
                    out[a, reg_max * k:reg_max * (k + 1)] = logits
                p = min(max(float(score), 0.011), 0.99)
                out[a, 4 * reg_max + int(cls)] = math.log(p / (1.0 - p))
                used.add(int(a))
                placed = True
                break
            if placed:
                break
    return out


def truth_detections(data: Any, split: str = "select") -> List[Any]:
    """The ground truth of a split as detections, per image in stream order: ``(x1, y1, x2, y2, class, score 0.9)`` in pixels of the training size."""
    gt = getattr(data, f"{split}_gt")
    ids, sizes = getattr(data, f"{split}_ids").tolist(), getattr(data, f"{split}_sizes")
    to_class = {cat: i for i, cat in data.idx_to_cat_id.items()}
    size = data.input_shape[0]
    out: List[Any] = []
    for image_id, (height, width) in zip(ids, sizes.tolist()):
        boxes = []
        for ann in gt.loadAnns(gt.getAnnIds(imgIds=[image_id], iscrowd=False)):
            x, y, w, h = ann["bbox"]
            boxes.append((x * size / width, y * size / height, (x + w) * size / width, (y + h) * size / height, to_class[ann["category_id"]], 0.9))
        out.append(boxes)
    return out


class StubForward:
    """A ``forward(x)`` that answers each image of the selection stream with a stored head output (found by its pixels), so a test controls what a model says."""

    def __init__(self, data: Any, outputs: Any) -> None:
        self.images = np.concatenate([np.asarray(images) for images, _ in data.select_ds])
        self.outputs = np.asarray(outputs, np.float32)
        self.calls = 0

    def __call__(self, x: Any) -> Any:
        self.calls += 1
        batch = np.asarray(x)
        rows = [int(np.argmin(np.abs(self.images - image).reshape(len(self.images), -1).max(axis=1))) for image in batch]
        return self.outputs[rows]


# ---------------------------------------------------------------------
# Fixtures and readers shared by the test modules
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return write_world(tmp_path_factory.mktemp("coco_layout"))


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("derived")


@pytest.fixture(scope="module")
def task_world(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("detection_task_world")
    built = write_world(root / "coco")
    built_cache(built, root / "cache")
    return SimpleNamespace(coco=built, root=root, cache=root / "cache")


@pytest.fixture()
def recipe(monkeypatch, registered):
    """The production tables as the tiny world needs them (a batch of 4, a margin and a floor for 5 classes): a test patches a row, never a knob."""
    patch_the_recipe(monkeypatch)


def request_of(world: SimpleNamespace, out: Any, **changes: Any) -> Dict[str, Any]:
    return task_request(world.coco, world.cache, out, **changes)


def rows(out: Any, name: str = "training_log.csv") -> List[Dict[str, str]]:
    with open(Path(out) / name, newline="") as handle:
        return list(csv.DictReader(handle))
