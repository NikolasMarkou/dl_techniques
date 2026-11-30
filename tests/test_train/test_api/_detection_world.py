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
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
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
