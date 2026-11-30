"""The ``object_detection`` task's data layer: ``train.common.detection_data`` (plan-2026-11-29T183107-d5e5ea4c, Phase 4m, Step 4).

A detection run reads one COCO-layout directory and the failure of each piece below is silent (a number moves, nothing raises):

1. **ONE reader.** The training labels, the ground truth of the selection and test splits and the ``max_boxes`` truncation all come from
   ``read_instances``. A crowd region is ground truth only (an ignore region for the scorer), never a trained box; a degenerate box is dropped by the
   loader's own rule and the label equals what ``COCO2017MultiTaskLoader._build_detection_labels`` builds, row for row.
2. **ONE stretch.** ``stretch_resize`` is the loader's PIL bilinear stretch, bit for bit; the cache, ``predict`` and the mAP inverse use it. Its
   inverse maps boxes back to the original pixels per axis.
3. **The cache.** Memmaps under ``<cache_dir>/coco<size>_<digest>/``, a ``complete.json`` marker written last, written atomically per file, resumable,
   never deleting. The digest refuses another size, seed, count, ``max_boxes`` or source json; a cache directory inside a git tree is refused.
4. **The streams.** The train stream is infinite, whole batches, a flip of image AND boxes keyed on ``(stream seed, counter)`` with no stateful op;
   the selection and test streams are finite, unshuffled (stream position IS the ground-truth id order), keyed on the split seed alone, with the
   ragged last batch kept and a stated length.

The world is the 20-image COCO layout of ``_detection_world`` written into ``tmp_path`` (no test reads the real COCO). The loader of the repository
is the oracle for labels, pixels and the mirror: it is read, never imported into the module under test as a shortcut for what the test asserts.
"""

import ast
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.callbacks.coco_map_callback import build_results
from dl_techniques.datasets.vision.coco_multitask_local import COCO2017MultiTaskLoader, COCOMultiTaskConfig
from dl_techniques.datasets.vision.splits import seeded_split_indices
from train.common import detection_data as dd
from train.common.pretrain_data import derive_stream_seed

from . import _detection_world as world_module
from ._detection_world import CATEGORY_IDS, CLASS_NAMES, MAX_BOXES, N_FIT, N_SELECT, SEED, SIZE, World

REPO_ROOT = Path(__file__).resolve().parents[3]
BATCH = 4
EVAL_BATCH = 3  # does not divide the 4 selection rows: the ragged last batch of 1 is kept
PIXEL_SCALE = np.float32(1.0 / 255.0)


# ---------------------------------------------------------------------------
# the world, its cache, and the oracle
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return world_module.write_world(tmp_path_factory.mktemp("coco_layout"))


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("derived")


@pytest.fixture(scope="module")
def built(world: World, cache_dir: Path) -> Path:
    return Path(dd.build_cache(**world_module.request(world, cache_dir)))


@pytest.fixture(scope="module")
def loader(world: World) -> COCO2017MultiTaskLoader:
    return COCO2017MultiTaskLoader(COCOMultiTaskConfig(
        coco_root=str(world.root), split="train2017", image_size=SIZE, batch_size=2, shuffle=False, augment=False,
        workers=1, use_multiprocessing=False, emit_boxes=True, max_boxes=MAX_BOXES))


@pytest.fixture(scope="module")
def instances(world: World) -> "dd.Instances":
    return dd.read_instances(str(world.train_json))


def load(world: World, cache_dir: Path, **changes: Any) -> "dd.DetectionBatches":
    asked = world_module.request(world, cache_dir)
    asked.update(batch_size=BATCH, eval_batch_size=EVAL_BATCH, stream_seed=None)
    asked.update(changes)
    return dd.load_detection_batches(**asked)


def first_batches(ds: "tf.data.Dataset", count: int) -> Tuple[np.ndarray, np.ndarray]:
    images, labels = [], []
    iterator = iter(ds)
    for _ in range(count):
        x, y = next(iterator)
        images.append(x.numpy())
        labels.append(y.numpy())
    del iterator
    return np.concatenate(images), np.concatenate(labels)


def whole_pass(ds: "tf.data.Dataset") -> Tuple[np.ndarray, np.ndarray, List[int]]:
    images, labels, sizes = [], [], []
    for x, y in ds:
        images.append(x.numpy())
        labels.append(y.numpy())
        sizes.append(int(x.shape[0]))
    return np.concatenate(images), np.concatenate(labels), sizes


def cache_rows(path: Path, split: str) -> Dict[str, np.ndarray]:
    return {kind: np.load(path / f"{split}_{kind}.npy") for kind in ("images", "labels", "ids", "sizes")}


def digest_of(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def copy_of(source: Path, target_parent: Path, name: str = None) -> Path:
    target = target_parent / (name or source.name)
    shutil.copytree(source, target)
    return target


# ---------------------------------------------------------------------------
# 1. one reader
# ---------------------------------------------------------------------------


class TestTheReader:
    def test_it_returns_every_image_with_its_size_sorted_by_id_and_the_classes_in_id_order(self, world: World, instances: "dd.Instances") -> None:
        assert [r.image_id for r in instances.images] == list(world.train_ids)
        assert all((r.height, r.width) == world.sizes[r.image_id] for r in instances.images)
        assert instances.category_ids == CATEGORY_IDS
        assert instances.class_names == CLASS_NAMES
        assert instances.cat_index == {cid: i for i, cid in enumerate(CATEGORY_IDS)}
        assert instances.idx_to_cat_id == {i: cid for i, cid in enumerate(CATEGORY_IDS)}

    def test_it_splits_an_images_annotations_into_boxes_and_crowd_regions_without_losing_one(self, world: World, instances: "dd.Instances") -> None:
        total_crowd = 0
        for record in instances.images:
            written = world.annotations[record.image_id]
            assert [a.id for a in record.annotations] == [a["id"] for a in written], "file order kept, crowd included"
            assert [a.id for a in record.boxes] == [a["id"] for a in written if not a["iscrowd"]]
            assert [a.id for a in record.crowd] == [a["id"] for a in written if a["iscrowd"]]
            total_crowd += len(record.crowd)
        assert total_crowd > 0, "the world must hold crowd regions for the crowd guards to mean something"


class TestTheLabels:
    def test_a_label_row_set_equals_what_the_loader_builds_for_every_fixture_image(self, world: World, instances: "dd.Instances", loader: COCO2017MultiTaskLoader) -> None:
        for record in instances.images:
            expected = loader._build_detection_labels(record.image_id)
            got = dd.label_rows(record, instances.cat_index, MAX_BOXES)
            assert got.dtype == np.float32 and got.shape == (MAX_BOXES, 5)
            np.testing.assert_array_equal(got, expected, err_msg=f"image {record.image_id}")

    def test_the_image_with_no_annotation_is_all_pad(self, world: World, instances: "dd.Instances") -> None:
        record = instances.images[world_module.EMPTY]
        assert record.annotations == ()
        assert (dd.label_rows(record, instances.cat_index, MAX_BOXES) == -1.0).all()

    def test_a_crowd_region_is_never_a_trained_box(self, world: World, instances: "dd.Instances") -> None:
        crowd_only = instances.images[world_module.CROWD_ONLY]
        assert len(crowd_only.crowd) == 1 and crowd_only.boxes == ()
        assert (dd.label_rows(crowd_only, instances.cat_index, MAX_BOXES) == -1.0).all(), "a crowd-only image trains on nothing"
        for record in instances.images:
            valid = int((dd.label_rows(record, instances.cat_index, MAX_BOXES)[:, 0] >= 0).sum())
            assert valid <= min(len(record.boxes), MAX_BOXES), f"image {record.image_id}: a crowd box became a row"

    def test_more_boxes_than_max_boxes_keep_the_first_ones_in_annotation_order(self, world: World, instances: "dd.Instances") -> None:
        record = instances.images[world_module.TOO_MANY]
        assert len(record.boxes) == world_module.BOXES_OF_THE_TOO_MANY_IMAGE > MAX_BOXES
        labels = dd.label_rows(record, instances.cat_index, MAX_BOXES)
        assert int((labels[:, 0] >= 0).sum()) == MAX_BOXES
        assert [int(c) for c in labels[:, 0]] == [instances.cat_index[a.category_id] for a in record.boxes[:MAX_BOXES]]

    def test_a_degenerate_box_is_dropped_and_an_overhanging_box_is_clipped_not_dropped(self, world: World, instances: "dd.Instances") -> None:
        record = instances.images[world_module.DEGENERATE_AND_OVERHANG]
        labels = dd.label_rows(record, instances.cat_index, MAX_BOXES)
        assert labels[0, 0] == -1.0, "the zero-width box leaves its row a pad row (the loader's rule)"
        assert labels[1, 0] >= 0 and labels[2, 0] >= 0
        assert labels[2, 3] == 1.0, "the box that overhangs the right edge ends at the edge"

    def test_every_valid_row_is_a_normalized_box_with_a_positive_extent(self, instances: "dd.Instances") -> None:
        for record in instances.images:
            labels = dd.label_rows(record, instances.cat_index, MAX_BOXES)
            valid = labels[labels[:, 0] >= 0]
            assert ((valid[:, 1:] >= 0.0) & (valid[:, 1:] <= 1.0)).all()
            assert (valid[:, 3] > valid[:, 1]).all() and (valid[:, 4] > valid[:, 2]).all()


class TestTheGroundTruth:
    def test_it_holds_every_annotation_of_its_images_crowd_included_and_no_other(self, world: World, instances: "dd.Instances") -> None:
        chosen = instances.images[:7]
        dataset = dd.ground_truth_dict(chosen, instances)
        assert [i["id"] for i in dataset["images"]] == [r.image_id for r in chosen]
        expected = [a for r in chosen for a in world.annotations[r.image_id]]
        assert [a["id"] for a in dataset["annotations"]] == [a["id"] for a in expected]
        assert sum(a["iscrowd"] for a in dataset["annotations"]) == sum(a["iscrowd"] for a in expected) > 0, "crowd regions are ground truth"
        assert [c["id"] for c in dataset["categories"]] == list(CATEGORY_IDS)
        assert all(a["bbox"] == e["bbox"] and a["area"] == e["area"] for a, e in zip(dataset["annotations"], expected)), "no box is rewritten"

    def test_a_pycocotools_object_built_from_it_indexes_the_crowd_flag_and_the_images(self, world: World, instances: "dd.Instances") -> None:
        coco = dd.build_coco(dd.ground_truth_dict(instances.images, instances))
        assert sorted(coco.getImgIds()) == list(world.train_ids)
        crowd = coco.getAnnIds(iscrowd=True)
        assert len(crowd) == sum(len(r.crowd) for r in instances.images) > 0
        assert len(coco.getAnnIds(iscrowd=False)) == sum(len(r.boxes) for r in instances.images)


# ---------------------------------------------------------------------------
# 2. one stretch and its inverse
# ---------------------------------------------------------------------------


class TestTheStretch:
    def test_it_equals_the_loaders_pixels_bit_for_bit_on_every_fixture_image(self, world: World, loader: COCO2017MultiTaskLoader) -> None:
        for image_id in world.train_ids:
            expected = loader._load_image(image_id, SIZE)
            pixels, (height, width) = dd.load_stretched(str(world.paths[image_id]), SIZE)
            assert pixels.dtype == np.uint8 and pixels.shape == (SIZE, SIZE, 3)
            assert (height, width) == world.sizes[image_id], "the original size comes with the pixels"
            np.testing.assert_array_equal(pixels.astype(np.float32) * PIXEL_SCALE, expected, err_msg=f"image {image_id}")

    def test_an_array_and_a_pil_image_give_the_same_pixels_as_the_file(self, world: World) -> None:
        from PIL import Image

        path = str(world.paths[world.train_ids[4]])
        from_file, _ = dd.load_stretched(path, SIZE)
        with Image.open(path) as image:
            image = image.convert("RGB")
            np.testing.assert_array_equal(dd.stretch_resize(image, SIZE), from_file)
            np.testing.assert_array_equal(dd.stretch_resize(np.asarray(image), SIZE), from_file)

    def test_the_stretch_is_not_a_crop_or_a_letterbox_the_whole_image_lands_on_the_square(self, world: World) -> None:
        # a picture whose left half is black and right half white stays split down the middle after a stretch of any aspect ratio
        from PIL import Image

        wide = np.zeros((20, 60, 3), np.uint8)
        wide[:, 30:] = 255
        out = dd.stretch_resize(Image.fromarray(wide), 32)
        assert out[:, :12].max() == 0 and out[:, 20:].min() == 255 and out.shape == (32, 32, 3)


class TestTheInverse:
    @pytest.mark.parametrize("height,width", [(40, 52), (76, 61), (480, 640), (333, 500)])
    def test_it_is_exact_on_a_non_square_original(self, height: int, width: int) -> None:
        original = np.array([[3.5, 7.25, 0.75 * width, 0.5 * height], [0.0, 0.0, float(width), float(height)]], np.float64)
        training = original * np.array([SIZE / width, SIZE / height, SIZE / width, SIZE / height])
        back = dd.stretch_inverse_boxes(training, height, width, SIZE)
        np.testing.assert_allclose(back, original, rtol=0, atol=1e-9)
        assert back.dtype == np.float64

    def test_a_box_that_overhangs_any_edge_is_cut_to_the_image(self) -> None:
        back = dd.stretch_inverse_boxes(np.array([[-2.0, -3.0, 40.0, 50.0]]), 100, 200, 32)
        np.testing.assert_allclose(back, [[0.0, 0.0, 200.0, 100.0]])

    def test_the_scorers_builder_and_the_inverse_agree_on_every_box(self) -> None:
        rng = np.random.default_rng(0)
        boxes = np.sort(rng.uniform(-4.0, SIZE + 4.0, size=(40, 2, 2)), axis=1).reshape(40, 4)  # (x1, y1, x2, y2), some overhanging
        per_image = [(boxes.astype(np.float32), np.linspace(0.9, 0.1, 40, dtype=np.float32), np.zeros(40, np.int32))]
        (height, width) = (61, 97)
        results = build_results(per_image, [9], {9: (height, width)}, {0: 5}, SIZE)
        back = dd.stretch_inverse_boxes(boxes.astype(np.float32), height, width, SIZE)
        kept = [(b[2] - b[0] > 0) and (b[3] - b[1] > 0) for b in back]
        assert len(results) == sum(kept) > 5
        for result, box in zip(results, back[np.array(kept)]):
            np.testing.assert_allclose(result["bbox"], [box[0], box[1], box[2] - box[0], box[3] - box[1]], rtol=0, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. the split
# ---------------------------------------------------------------------------


class TestTheSplit:
    def test_the_real_sizes_give_exactly_20000_fit_and_500_select_rows_by_the_seeded_arithmetic(self) -> None:
        fit, select, test = dd.split_rows(118287, 5000, 42, 20000, 500)
        assert (len(fit), len(select), len(test)) == (20000, 500, 5000)
        ref_fit, ref_select, ref_test = seeded_split_indices(118287, 5000, 42, 500 / 20500, 20500)
        np.testing.assert_array_equal(select, ref_select)
        np.testing.assert_array_equal(fit, ref_fit)
        np.testing.assert_array_equal(test, ref_test)

    def test_fit_and_select_are_disjoint_and_select_differs_across_seeds(self) -> None:
        fit, select, _ = dd.split_rows(118287, 5000, 42, 20000, 500)
        assert not set(fit.tolist()) & set(select.tolist())
        _, other, _ = dd.split_rows(118287, 5000, 43, 20000, 500)
        assert len(set(select.tolist()) & set(other.tolist())) < 20

    def test_the_requested_counts_are_exact_for_awkward_numbers(self) -> None:
        """``int(pool * (select / pool))`` can fall one short in floating point; the requested counts must come out exactly."""
        for n_select in list(range(1, 80)) + [333, 500, 997]:
            for n_fit in (1, 7, 12, 99, 1000, 20000):
                fit, select, _ = dd.split_rows(200000, 10, 3, n_fit, n_select)
                assert (len(fit), len(select)) == (n_fit, n_select), (n_fit, n_select)

    def test_a_pool_larger_than_the_train_set_is_refused_by_name(self) -> None:
        with pytest.raises(dd.DetectionDataError, match="max_train_images.*select_images|train2017"):
            dd.split_rows(15, 4, 42, 12, 4)

    def test_the_test_rows_are_all_of_the_val_set_unless_a_development_cap_is_asked(self) -> None:
        _, _, everything = dd.split_rows(100, 40, 1, 10, 5)
        _, _, capped = dd.split_rows(100, 40, 1, 10, 5, max_test_images=7)
        assert sorted(everything.tolist()) == list(range(40))
        assert capped.tolist() == everything[:7].tolist()


# ---------------------------------------------------------------------------
# 4. the cache
# ---------------------------------------------------------------------------


class TestTheCacheLayout:
    def test_the_directory_is_named_by_the_size_and_a_digest_and_holds_the_files_and_the_marker(self, world: World, cache_dir: Path, built: Path) -> None:
        digest = dd.cache_digest(**world_module.request(world, cache_dir))
        assert built.parent == cache_dir and built.name == f"coco{SIZE}_{digest[:16]}"
        files = {p.name for p in built.iterdir()}
        for split in ("fit", "select", "test"):
            assert {f"{split}_{kind}.npy" for kind in ("images", "labels", "ids", "sizes")} <= files
        assert {"select_gt.json", "test_gt.json", "meta.json", "complete.json"} <= files
        assert not [n for n in files if n.endswith(".partial") or n.endswith(".tmp")], "no half-written file is left behind"
        marker = json.loads((built / "complete.json").read_text())
        assert marker["digest"] == digest
        assert all((built / name).stat().st_size == size for name, size in marker["files"].items())
        assert (built / "complete.json").stat().st_mtime_ns >= max((built / n).stat().st_mtime_ns for n in files if n != "complete.json"), "the marker is last"

    def test_the_arrays_have_the_shapes_the_streams_read(self, built: Path) -> None:
        for split, count in (("fit", N_FIT), ("select", N_SELECT), ("test", world_module.VAL_IMAGES)):
            rows = cache_rows(built, split)
            assert rows["images"].shape == (count, SIZE, SIZE, 3) and rows["images"].dtype == np.uint8
            assert rows["labels"].shape == (count, MAX_BOXES, 5) and rows["labels"].dtype == np.float32
            assert rows["ids"].shape == (count,) and rows["ids"].dtype == np.int64
            assert rows["sizes"].shape == (count, 2)

    def test_the_rows_are_the_seeded_split_of_the_sorted_ids_and_the_three_splits_are_disjoint(self, world: World, built: Path) -> None:
        fit_idx, select_idx, test_idx = dd.split_rows(len(world.train_ids), len(world.val_ids), SEED, N_FIT, N_SELECT)
        train_ids = np.array(world.train_ids)
        fit, select, test = (cache_rows(built, s)["ids"] for s in ("fit", "select", "test"))
        np.testing.assert_array_equal(fit, train_ids[fit_idx])
        np.testing.assert_array_equal(select, train_ids[select_idx])
        np.testing.assert_array_equal(test, np.array(world.val_ids)[test_idx])
        assert not (set(fit.tolist()) & set(select.tolist())), "a selection image the model trained on would score a memorized one"
        assert not (set(fit.tolist()) | set(select.tolist())) & set(test.tolist())
        assert len(set(fit.tolist())) == N_FIT and len(set(select.tolist())) == N_SELECT
        assert sorted(test.tolist()) == list(world.val_ids), "the test split is every val image"

    def test_the_pixels_labels_and_sizes_are_what_the_one_stretch_and_the_one_reader_give(self, world: World, instances: "dd.Instances", built: Path) -> None:
        by_id = {r.image_id: r for r in instances.images}
        for split in ("fit", "select"):
            rows = cache_rows(built, split)
            for i, image_id in enumerate(rows["ids"].tolist()):
                pixels, hw = dd.load_stretched(str(world.paths[image_id]), SIZE)
                np.testing.assert_array_equal(rows["images"][i], pixels)
                np.testing.assert_array_equal(rows["labels"][i], dd.label_rows(by_id[image_id], instances.cat_index, MAX_BOXES))
                assert tuple(rows["sizes"][i]) == hw == world.sizes[image_id]

    def test_the_ground_truth_files_hold_the_crowd_regions_of_exactly_their_images(self, world: World, built: Path) -> None:
        for split, ids in (("select", cache_rows(built, "select")["ids"]), ("test", cache_rows(built, "test")["ids"])):
            document = json.loads((built / f"{split}_gt.json").read_text())
            assert [i["id"] for i in document["images"]] == ids.tolist(), "ground-truth order is stream order"
            written = [a for image_id in ids.tolist() for a in world.annotations[image_id]]
            assert sorted(a["id"] for a in document["annotations"]) == sorted(a["id"] for a in written)
            assert sum(a["iscrowd"] for a in document["annotations"]) == sum(a["iscrowd"] for a in written)
        select_doc = json.loads((built / "select_gt.json").read_text())
        assert sum(a["iscrowd"] for a in select_doc["annotations"]) > 0, "the selection ground truth must hold a crowd region for the control to bind"
        assert sum(1 for a in select_doc["annotations"] if not a["iscrowd"]) > 0

    def test_the_meta_names_the_classes_and_the_inputs_of_the_digest(self, built: Path) -> None:
        meta = json.loads((built / "meta.json").read_text())
        assert meta["class_names"] == list(CLASS_NAMES) and meta["category_ids"] == list(CATEGORY_IDS)
        assert meta["counts"] == {"fit": N_FIT, "select": N_SELECT, "test": world_module.VAL_IMAGES}
        assert {"image_size", "resize", "seed", "max_train_images", "select_images", "max_test_images", "max_boxes", "sources"} <= set(meta["inputs"])


class TestTheDigestRefusesAnotherCache:
    CHANGES = [("image_size", 64), ("seed", 43), ("max_train_images", 11), ("select_images", 3), ("max_boxes", 5), ("max_test_images", 3)]

    @pytest.mark.parametrize("field,value", CHANGES)
    def test_every_input_of_the_request_moves_the_digest(self, world: World, cache_dir: Path, field: str, value: Any) -> None:
        base = dd.cache_digest(**world_module.request(world, cache_dir))
        assert dd.cache_digest(**world_module.request(world, cache_dir, **{field: value})) != base

    def test_the_cache_directory_does_not(self, world: World, cache_dir: Path, tmp_path: Path) -> None:
        assert dd.cache_digest(**world_module.request(world, cache_dir)) == dd.cache_digest(**world_module.request(world, tmp_path))

    def test_a_changed_source_json_moves_the_digest(self, world: World, cache_dir: Path, tmp_path: Path) -> None:
        other = world_module.write_world(tmp_path / "other_layout")
        same = dd.cache_digest(**world_module.request(other, cache_dir))
        os.utime(other.train_json, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
        assert dd.cache_digest(**world_module.request(other, cache_dir)) != same, "a source file that changed means another cache"

    @pytest.mark.parametrize("field,value", CHANGES)
    def test_another_request_finds_no_cache_and_the_refusal_names_the_ones_that_exist(self, world: World, cache_dir: Path, built: Path, field: str, value: Any) -> None:
        with pytest.raises(dd.DetectionDataError, match="no cache") as raised:
            dd.check_cache(**world_module.request(world, cache_dir, **{field: value}))
        assert built.name in str(raised.value), "the sentence names the cache that exists and was built for something else"
        assert "build_cache" in str(raised.value)

    def test_the_refusal_lists_the_caches_that_exist_and_not_the_other_directories_that_share_the_area(self, world: World, built: Path, tmp_path: Path) -> None:
        # The derived-data area also holds other datasets' directories (`coco_instances_things80` on the real disk) and development caches whose
        # names carry no digest: none is a cache of this layout, and naming them in "the caches there were built for other requests" misleads.
        parent = tmp_path / "derived_with_company"
        parent.mkdir()
        copy_of(built, parent)
        for stranger in ("coco_instances_things80", f"coco{SIZE}_test_d5e5ea4c", "imagenette", f"coco{SIZE}_{'0' * 15}"):
            (parent / stranger).mkdir()
        with pytest.raises(dd.DetectionDataError, match="no cache") as raised:
            dd.check_cache(**world_module.request(world, parent, seed=SEED + 1))
        text = str(raised.value)
        assert built.name in text
        for stranger in ("coco_instances_things80", f"coco{SIZE}_test_d5e5ea4c", "imagenette", f"coco{SIZE}_{'0' * 15}"):
            assert stranger not in text, stranger

    @pytest.mark.parametrize("changes, test_images", [({}, None), ({"max_test_images": 3}, 3)])
    def test_the_refusal_counts_the_images_the_request_asks_for_and_says_how_fast_a_build_was_measured(self, world: World, cache_dir: Path, built: Path, changes: Dict[str, Any], test_images: Any) -> None:
        # The message once said "20,500 images" (the fit and selection images, typed) for a cache that holds those AND the val2017 test split (25,500 on the real request): the count is
        # derived from the request, and the rate is the measured one of the two real builds (719.47 s and 698.95 s for 25,500 images: 35 to 36 images per second), not the probe's projection.
        asked = world_module.request(world, cache_dir, seed=SEED + 1, **changes)
        n_val = len(json.loads(world.val_json.read_text())["images"])
        wanted = asked["max_train_images"] + asked["select_images"] + (n_val if test_images is None else test_images)
        assert wanted not in (20_500, 25_500), "the fixture must not equal a typed number"
        with pytest.raises(dd.DetectionDataError, match="no cache") as raised:
            dd.check_cache(**asked)
        text = str(raised.value)
        assert f"for {wanted:,} images" in text, text
        assert "35 to 36 images per second" in text and "20,500" not in text and "about 10 minutes" not in text, text

    @pytest.mark.parametrize("field,value", CHANGES)
    def test_a_directory_renamed_to_another_requests_digest_is_refused_naming_the_input_that_differs(self, world: World, cache_dir: Path, built: Path, tmp_path: Path, field: str, value: Any) -> None:
        asked = world_module.request(world, cache_dir, **{field: value})
        parent = tmp_path / f"derived_{field}"
        parent.mkdir()
        liar = copy_of(built, parent, f"coco{asked['image_size']}_{dd.cache_digest(**asked)[:16]}")
        with pytest.raises(dd.DetectionDataError, match=field):
            dd.check_cache(**{**asked, "cache_dir": str(liar.parent)})


class TestTheCacheIsCheckedBeforeItIsRead:
    def test_a_complete_cache_is_accepted_and_describes_itself(self, world: World, cache_dir: Path, built: Path) -> None:
        info = dd.check_cache(**world_module.request(world, cache_dir))
        assert Path(info.path) == built and info.digest == dd.cache_digest(**world_module.request(world, cache_dir))
        assert info.meta["counts"]["fit"] == N_FIT

    def test_a_directory_without_its_marker_is_incomplete(self, world: World, cache_dir: Path, built: Path, tmp_path: Path) -> None:
        copy = copy_of(built, tmp_path)
        (copy / "complete.json").rename(copy / "complete.json.moved")
        with pytest.raises(dd.DetectionDataError, match="incomplete"):
            dd.check_cache(**world_module.request(world, tmp_path))

    def test_a_file_whose_size_differs_from_the_marker_is_refused(self, world: World, cache_dir: Path, built: Path, tmp_path: Path) -> None:
        copy = copy_of(built, tmp_path)
        with open(copy / "fit_images.npy", "ab") as handle:
            handle.write(b"\0")
        with pytest.raises(dd.DetectionDataError, match="fit_images.npy.*bytes"):
            dd.check_cache(**world_module.request(world, tmp_path))

    def test_a_missing_file_is_refused(self, world: World, built: Path, tmp_path: Path) -> None:
        copy = copy_of(built, tmp_path)
        (copy / "select_labels.npy").rename(copy / "elsewhere.npy")
        with pytest.raises(dd.DetectionDataError, match="select_labels.npy"):
            dd.check_cache(**world_module.request(world, tmp_path))

    def test_a_root_without_the_coco_json_is_refused_by_name_before_anything_else(self, world: World, cache_dir: Path, tmp_path: Path) -> None:
        with pytest.raises(dd.DetectionDataError, match="instances_train2017.json"):
            dd.check_cache(**world_module.request(world, cache_dir, root=str(tmp_path / "no_coco_here")))
        with pytest.raises(dd.DetectionDataError, match="instances_train2017.json"):
            dd.build_cache(**world_module.request(world, cache_dir, root=str(tmp_path / "no_coco_here")))

    def test_a_cache_directory_inside_a_git_tree_is_refused_to_build_and_to_read(self, world: World, tmp_path: Path) -> None:
        fake = tmp_path / "checkout"
        fake.mkdir()
        (fake / ".git").write_text("gitdir: elsewhere\n")  # a worktree has a .git FILE
        for cache in (fake / "derived", fake):
            with pytest.raises(dd.DetectionDataError, match="git tree"):
                dd.build_cache(**world_module.request(world, cache))
            with pytest.raises(dd.DetectionDataError, match="git tree"):
                dd.check_cache(**world_module.request(world, cache))
        assert not (fake / "derived").exists(), "refused before a directory is made"

    def test_the_repository_this_module_lives_in_is_a_git_tree(self, world: World) -> None:
        with pytest.raises(dd.DetectionDataError, match="git tree"):
            dd.build_cache(**world_module.request(world, REPO_ROOT / "results" / "never_written"))
        assert not (REPO_ROOT / "results" / "never_written").exists()


class TestTheBuildIsResumableAndNeverDeletes:
    def test_building_again_is_a_no_op_that_rewrites_no_file(self, world: World, cache_dir: Path, built: Path) -> None:
        before = {p.name: p.stat().st_mtime_ns for p in built.iterdir()}
        again = Path(dd.build_cache(**world_module.request(world, cache_dir)))
        assert again == built and {p.name: p.stat().st_mtime_ns for p in built.iterdir()} == before

    def test_a_cache_missing_its_marker_and_one_split_is_finished_without_touching_the_files_already_written(self, world: World, built: Path, tmp_path: Path) -> None:
        copy = copy_of(built, tmp_path)
        keep = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in copy.iterdir() if p.name.startswith(("fit_", "select_"))}
        for name in ("complete.json", "test_images.npy", "test_gt.json"):
            (copy / name).rename(copy / (name + ".moved"))
        (copy / "foreign.txt").write_text("not mine")
        dd.build_cache(**world_module.request(world, tmp_path))
        assert (copy / "complete.json").is_file()
        assert {n: (copy / n).stat().st_mtime_ns for n in keep} == {n: v[0] for n, v in keep.items()}, "an existing file is not rewritten"
        np.testing.assert_array_equal(np.load(copy / "test_images.npy"), np.load(built / "test_images.npy"))
        assert (copy / "foreign.txt").read_text() == "not mine", "the builder never deletes what it did not write"
        assert (copy / "test_images.npy.moved").is_file(), "nor what it set aside"

    def test_a_failure_in_the_middle_leaves_no_marker_and_no_final_file_and_the_next_build_finishes(self, world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        real = dd.load_stretched
        calls = {"n": 0}

        def flaky(path: str, size: int):
            calls["n"] += 1
            if calls["n"] == 5:
                raise OSError("disk went away")
            return real(path, size)

        monkeypatch.setattr(dd, "load_stretched", flaky)
        with pytest.raises(dd.DetectionDataError, match="disk went away"):
            dd.build_cache(**world_module.request(world, tmp_path, ))
        (directory,) = [p for p in tmp_path.iterdir() if p.name.startswith("coco")]
        assert not (directory / "complete.json").exists()
        assert not (directory / "fit_images.npy").exists(), "a half-written array never has its final name"
        monkeypatch.setattr(dd, "load_stretched", real)
        done = Path(dd.build_cache(**world_module.request(world, tmp_path)))
        assert done == directory and (done / "complete.json").is_file()
        info = dd.check_cache(**world_module.request(world, tmp_path))
        assert Path(info.path) == done

    def test_a_file_that_does_not_decode_is_refused_naming_it(self, world: World, tmp_path: Path) -> None:
        broken = world_module.write_world(tmp_path / "broken_layout")
        victim = broken.paths[broken.train_ids[7]]
        victim.write_bytes(b"this is not a jpeg")
        with pytest.raises(dd.DetectionDataError, match=victim.name):
            dd.build_cache(**world_module.request(broken, tmp_path / "derived_broken", max_train_images=16, select_images=4))

    def test_an_image_whose_pixels_disagree_with_its_json_size_is_refused_naming_it(self, world: World, tmp_path: Path) -> None:
        lying = world_module.write_world(tmp_path / "lying_layout")
        document = json.loads(lying.train_json.read_text())
        document["images"][3]["width"] += 5
        lying.train_json.write_text(json.dumps(document))
        # every train image is in the pool of 16 only if it is drawn: ask for all 20
        with pytest.raises(dd.DetectionDataError, match=r"json says"):
            dd.build_cache(**world_module.request(lying, tmp_path / "derived_lying", max_train_images=16, select_images=4))

    def test_val_ids_that_overlap_the_train_ids_are_refused(self, world: World, tmp_path: Path) -> None:
        shared = world_module.write_world(tmp_path / "shared_layout")
        shutil.copy(shared.train_json, shared.val_json)
        shutil.copytree(shared.root / "train2017", shared.root / "val2017", dirs_exist_ok=True)
        with pytest.raises(dd.DetectionDataError, match="both"):
            dd.build_cache(**world_module.request(shared, tmp_path / "derived_shared"))

    def test_a_development_cap_on_the_test_split_builds_a_smaller_test_split_and_a_cache_of_its_own(self, world: World, cache_dir: Path, built: Path, tmp_path: Path) -> None:
        small = Path(dd.build_cache(**world_module.request(world, tmp_path, max_test_images=3)))
        assert small != built and len(np.load(small / "test_ids.npy")) == 3
        assert np.load(small / "test_ids.npy").tolist() == np.load(built / "test_ids.npy")[:3].tolist()


# ---------------------------------------------------------------------------
# 5. the streams
# ---------------------------------------------------------------------------


class TestTheSelectionAndTestStreams:
    def test_stream_position_is_ground_truth_order_and_the_pixels_are_the_cached_rows(self, world: World, cache_dir: Path, built: Path) -> None:
        batches = load(world, cache_dir)
        for ds, split, ids, count in ((batches.select_ds, "select", batches.select_ids, N_SELECT), (batches.test_ds, "test", batches.test_ids, world_module.VAL_IMAGES)):
            rows = cache_rows(built, split)
            images, labels, sizes = whole_pass(ds)
            assert images.dtype == np.float32 and images.shape == (count, SIZE, SIZE, 3)
            np.testing.assert_array_equal(images, rows["images"].astype(np.float32) * PIXEL_SCALE)
            np.testing.assert_array_equal(labels, rows["labels"])
            np.testing.assert_array_equal(ids, rows["ids"])
            assert sum(sizes) == count

    def test_the_ground_truth_is_in_the_same_order_as_the_stream(self, world: World, cache_dir: Path) -> None:
        batches = load(world, cache_dir)
        assert batches.select_gt.getImgIds() == batches.select_ids.tolist(), "the ground truth lists its images in stream order"
        assert [int(i) for i in batches.select_ids] == [i["id"] for i in json.loads((Path(batches.cache_path) / "select_gt.json").read_text())["images"]]
        np.testing.assert_array_equal(batches.select_sizes, np.array([world.sizes[int(i)] for i in batches.select_ids]))
        assert len(batches.select_gt.getAnnIds(iscrowd=True)) > 0

    def test_the_ragged_last_batch_is_kept_and_the_length_is_stated(self, world: World, cache_dir: Path) -> None:
        batches = load(world, cache_dir)
        assert [int(x.shape[0]) for x, _ in batches.select_ds] == [EVAL_BATCH, N_SELECT - EVAL_BATCH]
        assert batches.val_steps == 2 and int(batches.select_ds.cardinality()) == 2
        assert batches.test_steps == int(batches.test_ds.cardinality()) == 2
        assert (batches.n_train, batches.n_select, batches.n_test) == (N_FIT, N_SELECT, world_module.VAL_IMAGES)

    def test_both_streams_are_unaffected_by_the_stream_seed_and_by_a_resume(self, world: World, cache_dir: Path) -> None:
        reference = None
        for stream_seed in (None, 7, 4_000_000_000):
            batches = load(world, cache_dir, stream_seed=stream_seed)
            got = [digest_of(*whole_pass(ds)[:2]) for ds in (batches.select_ds, batches.test_ds)]
            reference = reference or got
            assert got == reference, f"stream seed {stream_seed} moved a selection or test row"
        resumed = load(world, cache_dir).with_stream(100)
        assert [digest_of(*whole_pass(ds)[:2]) for ds in (resumed.select_ds, resumed.test_ds)] == reference

    def test_a_second_pass_gives_the_same_rows_in_the_same_order(self, world: World, cache_dir: Path) -> None:
        batches = load(world, cache_dir)
        assert digest_of(*whole_pass(batches.select_ds)[:2]) == digest_of(*whole_pass(batches.select_ds)[:2])

    def test_the_selection_stream_is_not_shuffled_by_the_global_seed(self, world: World, cache_dir: Path) -> None:
        digests = []
        for global_seed in (1, 2):
            tf.random.set_seed(global_seed)
            digests.append(digest_of(*whole_pass(load(world, cache_dir).select_ds)[:2]))
        assert digests[0] == digests[1]


class TestTheTrainStream:
    def test_it_is_infinite_and_gives_whole_float_batches_with_labels_in_the_loss_format(self, world: World, cache_dir: Path) -> None:
        batches = load(world, cache_dir)
        assert int(batches.train_ds.cardinality()) == tf.data.INFINITE_CARDINALITY
        assert batches.steps_per_epoch == N_FIT // BATCH == 3
        images, labels = first_batches(batches.train_ds, 7)
        assert images.shape == (7 * BATCH, SIZE, SIZE, 3) and images.dtype == np.float32 and labels.shape == (7 * BATCH, MAX_BOXES, 5)
        assert 0.0 <= images.min() and images.max() <= 1.0 and images.max() > 0.5
        assert labels.dtype == np.float32

    def test_each_element_is_a_stored_row_or_its_exact_mirror_image_and_boxes_together(self, world: World, cache_dir: Path, built: Path) -> None:
        rows = cache_rows(built, "fit")
        stored_images = rows["images"].astype(np.float32) * PIXEL_SCALE
        batches = load(world, cache_dir)
        images, labels = first_batches(batches.train_ds, 60)  # 240 elements: 20 passes over 12 rows
        flipped = 0
        for image, label in zip(images, labels):
            matches = [(i, False) for i in range(N_FIT) if np.array_equal(image, stored_images[i])]
            matches += [(i, True) for i in range(N_FIT) if np.array_equal(image, stored_images[i][:, ::-1, :])]
            assert len(matches) == 1, "an element is exactly one stored row, flipped or not"
            row, is_flipped = matches[0]
            expected = COCO2017MultiTaskLoader._hflip_boxes(rows["labels"][row]) if is_flipped else rows["labels"][row]
            np.testing.assert_array_equal(label, expected, err_msg="the boxes moved with the image or they did not: they must")
            flipped += int(is_flipped)
            valid = label[label[:, 0] >= 0]
            assert ((valid[:, 1:] >= 0.0) & (valid[:, 1:] <= 1.0)).all() and (valid[:, 3] > valid[:, 1]).all()
        assert 0.35 < flipped / len(images) < 0.65, f"{flipped} of {len(images)} flipped"

    def test_one_epoch_pass_visits_every_fit_row_once(self, world: World, cache_dir: Path, built: Path) -> None:
        stored = cache_rows(built, "fit")["images"].astype(np.float32) * PIXEL_SCALE
        images, _ = first_batches(load(world, cache_dir).train_ds, N_FIT // BATCH)
        seen = []
        for image in images:
            seen.append(next(i for i in range(N_FIT) if np.array_equal(image, stored[i]) or np.array_equal(image, stored[i][:, ::-1, :])))
        assert sorted(seen) == list(range(N_FIT))

    def test_the_mirror_is_the_loaders_own_on_every_cached_label_and_a_left_edge_box_lands_on_the_right_edge(self, built: Path) -> None:
        labels = np.concatenate([cache_rows(built, s)["labels"] for s in ("fit", "select", "test")])
        got = dd.mirror_labels(tf.constant(labels)).numpy()
        expected = np.stack([COCO2017MultiTaskLoader._hflip_boxes(label) for label in labels])
        np.testing.assert_array_equal(got, expected)
        edge = np.full((MAX_BOXES, 5), -1.0, np.float32)
        edge[0] = [7.0, 0.0, 0.2, 0.3, 0.6]
        mirrored = dd.mirror_labels(tf.constant(edge)).numpy()
        np.testing.assert_allclose(mirrored[0], [7.0, 0.7, 0.2, 1.0, 0.6], atol=1e-7)
        assert (mirrored[1:] == -1.0).all(), "pad rows are untouched"

    def test_the_same_stream_seed_and_counter_give_the_same_flip_whatever_the_global_seed_and_the_order_of_building(self, world: World, cache_dir: Path) -> None:
        digests = []
        for global_seed in (1, 2, 1):
            tf.random.set_seed(global_seed)
            digests.append(digest_of(*first_batches(load(world, cache_dir).train_ds, 5)))
        assert digests[0] == digests[1] == digests[2], "a stateful random op would follow the global seed"

    def test_two_iterations_of_the_same_stream_start_from_the_same_counter(self, world: World, cache_dir: Path) -> None:
        ds = load(world, cache_dir).train_ds
        assert digest_of(*first_batches(ds, 4)) == digest_of(*first_batches(ds, 4))

    def test_another_stream_seed_gives_another_order_and_other_flips(self, world: World, cache_dir: Path) -> None:
        a = digest_of(*first_batches(load(world, cache_dir).train_ds, 3))
        b = digest_of(*first_batches(load(world, cache_dir, stream_seed=7).train_ds, 3))
        assert a != b

    def test_a_resumed_stream_differs_from_the_fresh_one_and_from_the_next_count(self, world: World, cache_dir: Path) -> None:
        fresh = load(world, cache_dir)
        d_fresh = digest_of(*first_batches(fresh.train_ds, 3))
        at_100, at_101, at_0 = fresh.with_stream(100), fresh.with_stream(101), fresh.with_stream(0)
        digests = {digest_of(*first_batches(b.train_ds, 3)) for b in (at_100, at_101, at_0)}
        assert len(digests) == 3 and d_fresh not in digests
        assert at_100.stream_seed == derive_stream_seed(SEED, 100) != fresh.stream_seed == SEED
        assert at_100.seed == SEED and at_100.request["stream_seed"] == derive_stream_seed(SEED, 100)
        assert (at_100.steps_per_epoch, at_100.n_train, at_100.n_select, at_100.n_test) == (fresh.steps_per_epoch, fresh.n_train, fresh.n_select, fresh.n_test)

    @pytest.mark.parametrize("bad", [None, True, 1.5, "7", -1])
    def test_a_resume_is_asked_for_by_a_count_of_completed_steps_and_nothing_else(self, world: World, cache_dir: Path, bad: Any) -> None:
        with pytest.raises((TypeError, ValueError)):
            load(world, cache_dir).with_stream(bad)

    def test_the_stream_is_the_same_in_a_fresh_process_and_the_process_exits_after_teardown(self, world: World, cache_dir: Path) -> None:
        asked = world_module.request(world, cache_dir)
        asked.update(batch_size=BATCH, eval_batch_size=EVAL_BATCH, stream_seed=None)
        code = (
            "import gc, hashlib, json, sys\n"
            "from train.common import detection_data as dd\n"
            "b = dd.load_detection_batches(**json.loads(sys.argv[1]))\n"
            "h = hashlib.sha256()\n"
            "it = iter(b.train_ds)\n"
            "for _ in range(4):\n"
            "    x, y = next(it)\n"
            "    h.update(x.numpy().tobytes()); h.update(y.numpy().tobytes())\n"
            "print('DIGEST', h.hexdigest(), flush=True)\n"
            "del it, b\n"
            "gc.collect()\n"
            "print('TEARDOWN', flush=True)\n")
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "CUDA_VISIBLE_DEVICES": "", "TF_CPP_MIN_LOG_LEVEL": "3"}
        proc = subprocess.Popen([sys.executable, "-c", code, json.dumps(asked)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, cwd=REPO_ROOT)
        digest = None
        try:
            for line in proc.stdout:
                if line.startswith("DIGEST"):
                    digest = line.split()[1]
                if line.startswith("TEARDOWN"):
                    break
            started = time.monotonic()
            code_out = proc.wait(timeout=60)
            assert code_out == 0 and time.monotonic() - started < 60, "the infinite stream must not keep the process alive after teardown"
        finally:
            if proc.poll() is None:
                proc.kill()  # our own child, by PID
                proc.wait()
        h = hashlib.sha256()
        for x, y in load(world, cache_dir).train_ds.take(4):
            h.update(x.numpy().tobytes())
            h.update(y.numpy().tobytes())
        assert digest == h.hexdigest(), "the same (seed, counter) gives the same elements in another process"


class TestTheDataObject:
    def test_it_states_what_the_run_sequence_and_the_instrument_read(self, world: World, cache_dir: Path, built: Path) -> None:
        batches = load(world, cache_dir)
        assert batches.input_shape == (SIZE, SIZE, 3) and batches.num_classes == len(CATEGORY_IDS) == 5
        assert batches.class_names == CLASS_NAMES and batches.idx_to_cat_id == {i: c for i, c in enumerate(CATEGORY_IDS)}
        assert (batches.seed, batches.stream_seed) == (SEED, SEED)
        assert Path(batches.cache_path) == built and batches.cache_digest == dd.cache_digest(**world_module.request(world, cache_dir))
        assert batches.select_ids.tolist() == np.load(built / "select_ids.npy").tolist()
        assert str(N_SELECT) in batches.selection_split and "train2017" in batches.selection_split and "val2017" in batches.test_split

    def test_it_is_frozen_and_keeps_the_request_that_built_it(self, world: World, cache_dir: Path) -> None:
        batches = load(world, cache_dir)
        with pytest.raises(dataclasses.FrozenInstanceError):
            batches.seed = 1  # type: ignore[misc]
        assert batches.request["batch_size"] == BATCH and batches.request["image_size"] == SIZE

    @pytest.mark.parametrize("change", [{"batch_size": 0}, {"eval_batch_size": 0}, {"batch_size": N_FIT + 1}, {"seed": True}, {"batch_size": 2.5}])
    def test_a_bad_count_is_refused_before_any_data_is_read(self, world: World, cache_dir: Path, change: Dict[str, Any]) -> None:
        with pytest.raises((TypeError, ValueError)):
            load(world, cache_dir, **change)

    def test_a_missing_cache_is_refused_with_the_check_cache_sentence(self, world: World, tmp_path: Path) -> None:
        with pytest.raises(dd.DetectionDataError, match="no cache"):
            load(world, tmp_path)


# ---------------------------------------------------------------------------
# 6. structure the guards above cannot see
# ---------------------------------------------------------------------------


class TestTheModuleItself:
    SOURCE = Path(dd.__file__)

    def test_the_cache_is_never_copied_into_memory_through_from_tensor_slices(self) -> None:
        calls = [n for n in ast.walk(ast.parse(self.SOURCE.read_text())) if isinstance(n, ast.Attribute) and n.attr in ("from_tensor_slices", "from_tensors")]
        assert calls == [], "from_tensor_slices of the cache peaks at 3.2 times its size in RAM (D-003)"

    def test_no_random_op_of_the_stateful_family_is_used(self) -> None:
        dotted = set()
        for node in ast.walk(ast.parse(self.SOURCE.read_text())):
            if isinstance(node, ast.Attribute):
                parts, current = [node.attr], node.value
                while isinstance(current, ast.Attribute):
                    parts.append(current.attr)
                    current = current.value
                if isinstance(current, ast.Name):
                    parts.append(current.id)
                dotted.add(".".join(reversed(parts)))
        stateful = {n for n in dotted if n in ("tf.random.uniform", "tf.random.normal", "tf.image.random_flip_left_right", "tf.random.shuffle")
                    or n.endswith(".shuffle")}
        assert stateful == set(), f"stateful: {stateful}; the stream is keyed on (stream seed, counter)"
        assert "tf.random.stateless_uniform" in dotted, "the flip is drawn from the stateless op"

    def test_there_is_no_print_no_bare_handler_and_no_deletion(self) -> None:
        tree = ast.parse(self.SOURCE.read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        assert not [c for c in calls if isinstance(c.func, ast.Name) and c.func.id == "print"]
        assert not [h for h in ast.walk(tree) if isinstance(h, ast.ExceptHandler) and (h.type is None or (isinstance(h.type, ast.Name) and h.type.id in ("Exception", "BaseException")))]
        deleters = {"unlink", "rmtree", "remove", "rmdir", "removedirs"}
        assert not [c for c in calls if isinstance(c.func, ast.Attribute) and c.func.attr in deleters], "the builder never deletes"

    def test_the_api_package_does_not_load_this_module_at_import(self) -> None:
        code = "import sys\nimport train.api, train.api.cli\nprint('LOADED', 'train.common.detection_data' in sys.modules, 'tensorflow' in sys.modules)\n"
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=REPO_ROOT,
                              env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "CUDA_VISIBLE_DEVICES": ""})
        assert done.returncode == 0, done.stderr[-1500:]
        assert done.stdout.strip().splitlines()[-1] == "LOADED False False"

    def test_the_constants_the_task_reads_are_the_measured_ones(self) -> None:
        assert dd.MAX_BOXES == 64, "P3 (D-026): the smallest of 40, 64, 100 that drops under 0.05 percent of train boxes"
        assert (dd.DEFAULT_FIT_IMAGES, dd.DEFAULT_SELECT_IMAGES, dd.DEFAULT_EVAL_BATCH) == (20000, 500, 50)
        assert dd.DEFAULT_CACHE_DIR == "/media/arxwn/data0_4tb/derived"
        assert dd.PIXEL_SCALE == pytest.approx(1.0 / 255.0)
