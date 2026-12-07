"""Tests for COCOMAPCallback — COCO mAP eval at epoch end.

Three test levels:
1. Scoring path on hand-crafted detection dicts (no model, no GPU).
2. Empty / graceful cases.
3. Full integration: tiny model + real val subset → finite mAP, no crash.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List
from unittest.mock import MagicMock

import keras
import numpy as np
import pytest


pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ---------------------------------------------------------------------------
# _score_results — the pycocotools-dependent path, tested in isolation
# ---------------------------------------------------------------------------


class TestScoreResults:
    def _make_fake_loader(self, tmp_path):
        """Build a minimal pycocotools COCO with 2 images + 3 annotations."""
        import json
        from pycocotools.coco import COCO

        gt = {
            "images": [
                {"id": 1, "height": 100, "width": 100, "file_name": "img1.jpg"},
                {"id": 2, "height": 100, "width": 100, "file_name": "img2.jpg"},
            ],
            "annotations": [
                {
                    "id": 10, "image_id": 1, "category_id": 1,
                    "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0,
                },
                {
                    "id": 11, "image_id": 1, "category_id": 2,
                    "bbox": [50, 50, 20, 20], "area": 400, "iscrowd": 0,
                },
                {
                    "id": 12, "image_id": 2, "category_id": 1,
                    "bbox": [30, 30, 40, 40], "area": 1600, "iscrowd": 0,
                },
            ],
            "categories": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}],
        }
        path = os.path.join(str(tmp_path), "gt.json")
        with open(path, "w") as f:
            json.dump(gt, f)
        coco = COCO(path)

        fake = MagicMock()
        fake.coco = coco
        fake.image_ids = [1, 2]
        fake.idx_to_cat_id = {0: 1, 1: 2}  # model class 0 → COCO cat 1, etc.
        fake.config = MagicMock()
        fake.config.batch_size = 2
        return fake

    def _build_callback(self, fake_loader):
        from dl_techniques.callbacks.coco_map_callback import COCOMAPCallback
        return COCOMAPCallback(
            val_loader=fake_loader,
            image_size=100,  # match GT image size for 1:1 coord scaling
            num_classes=2,
            reg_max=4,
            strides=(10, 20, 50),
            suppress_stdout=True,
        )

    def test_empty_results_with_no_evaluated_images_returns_nan(self, tmp_path):
        fake = self._make_fake_loader(tmp_path)
        cb = self._build_callback(fake)
        # Empty evaluated_ids means no images were evaluated - this should return NaN
        ap50, ap5095 = cb._score_results([], [])
        assert math.isnan(ap50)
        assert math.isnan(ap5095)

    def test_perfect_predictions_high_map(self, tmp_path):
        """Feed pycocotools the GT boxes as predictions with high score → mAP ~1.0."""
        fake = self._make_fake_loader(tmp_path)
        cb = self._build_callback(fake)
        results: List[Dict[str, Any]] = [
            {"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.99},
            {"image_id": 1, "category_id": 2, "bbox": [50, 50, 20, 20], "score": 0.99},
            {"image_id": 2, "category_id": 1, "bbox": [30, 30, 40, 40], "score": 0.99},
        ]
        ap50, ap5095 = cb._score_results(results, [1, 2])
        assert ap50 >= 0.99, f"expected near-perfect mAP@50, got {ap50}"
        assert ap5095 >= 0.99, f"expected near-perfect mAP@50:95, got {ap5095}"

    def test_wrong_class_low_map(self, tmp_path):
        """Correct boxes but wrong class → mAP ≈ 0."""
        fake = self._make_fake_loader(tmp_path)
        cb = self._build_callback(fake)
        # Every detection is miss-classified (swap 1 ↔ 2).
        results: List[Dict[str, Any]] = [
            {"image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20], "score": 0.99},
            {"image_id": 1, "category_id": 1, "bbox": [50, 50, 20, 20], "score": 0.99},
            {"image_id": 2, "category_id": 2, "bbox": [30, 30, 40, 40], "score": 0.99},
        ]
        ap50, _ = cb._score_results(results, [1, 2])
        assert ap50 <= 0.05, f"wrong-class predictions should score near 0, got {ap50}"


# ---------------------------------------------------------------------------
# on_epoch_end robustness
# ---------------------------------------------------------------------------


class TestOnEpochEnd:
    def _setup(self, tmp_path, skip=False):
        from dl_techniques.callbacks.coco_map_callback import COCOMAPCallback
        import json
        from pycocotools.coco import COCO

        gt = {
            "images": [{"id": 1, "height": 32, "width": 32, "file_name": "x.jpg"}],
            "annotations": [{
                "id": 1, "image_id": 1, "category_id": 1,
                "bbox": [4, 4, 8, 8], "area": 64, "iscrowd": 0,
            }],
            "categories": [{"id": 1, "name": "a"}],
        }
        path = os.path.join(str(tmp_path), "gt.json")
        with open(path, "w") as f:
            json.dump(gt, f)

        coco = COCO(path)
        fake = MagicMock()
        fake.coco = coco
        fake.image_ids = [1]
        fake.idx_to_cat_id = {0: 1}
        fake.config = MagicMock()
        fake.config.batch_size = 1
        fake.__len__ = lambda self=None: 1
        # Model output: all logits zero → low scores → no detections pass threshold.
        A = 0
        for s in (4, 8, 16):
            A += (32 // s) * (32 // s)
        y_pred_zero = np.zeros((1, A, 4 * 4 + 1), dtype=np.float32)
        fake.__getitem__ = lambda self=None, i=0: (
            np.zeros((1, 32, 32, 3), dtype=np.float32),
            {"detection": np.zeros((1, 50, 5), dtype=np.float32)},
        )

        cb = COCOMAPCallback(
            val_loader=fake,
            image_size=32,
            num_classes=1,
            reg_max=4,
            strides=(4, 8, 16),
            frequency=1,
            score_threshold=0.99,  # force zero detections with default logits
            suppress_stdout=True,
        )
        # Fake model that returns the zeros detection tensor.
        model = MagicMock()
        model.return_value = {"detection": keras.ops.convert_to_tensor(y_pred_zero)}
        cb.set_model(model)
        return cb

    def test_frequency_skip(self, tmp_path):
        cb = self._setup(tmp_path)
        cb.frequency = 2
        logs: Dict[str, Any] = {}
        cb.on_epoch_end(0, logs)  # epoch 0 + 1 = 1, not divisible by 2
        assert "val_map50" not in logs
        cb.on_epoch_end(1, logs)  # epoch 1 + 1 = 2, divisible by 2
        assert "val_map50" in logs

    def test_empty_predictions_returns_zero_without_crash(self, tmp_path):
        cb = self._setup(tmp_path)
        logs: Dict[str, Any] = {}
        cb.on_epoch_end(0, logs)
        assert logs["val_map50"] == pytest.approx(0.0)
        assert logs["val_map5095"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# D-017: a failed evaluation is NaN, never a fabricated 0.0
# ---------------------------------------------------------------------------


class TestAFailedEvaluationIsNotAScore:
    """``ModelCheckpoint(save_best_only, mode='max')`` saves a 0.0 as the first best.

    NaN counts as a non-improvement for both Keras monitors (measured in the
    plan's findings), so NaN is the only value that leaves the History column
    stable and saves nothing.
    """

    _setup = TestOnEpochEnd._setup

    def test_a_model_that_raises_logs_nan_and_a_traceback(self, tmp_path, caplog):
        cb = self._setup(tmp_path)
        cb.set_model(MagicMock(side_effect=RuntimeError("boom")))
        logs: Dict[str, Any] = {}
        with caplog.at_level("WARNING", logger="dl"):
            cb.on_epoch_end(0, logs)
        assert math.isnan(logs["val_map50"])
        assert math.isnan(logs["val_map5095"])
        failures = [r for r in caplog.records if "eval failed" in r.getMessage()]
        assert failures and failures[0].exc_info is not None

    def test_a_missing_detection_key_logs_nan(self, tmp_path):
        cb = self._setup(tmp_path)
        cb.set_model(MagicMock(return_value={"segmentation": np.zeros((1, 2))}))
        logs: Dict[str, Any] = {}
        cb.on_epoch_end(0, logs)
        assert math.isnan(logs["val_map50"])
        assert math.isnan(logs["val_map5095"])

    def test_a_loadres_failure_is_nan(self, tmp_path):
        cb = self._setup(tmp_path)
        bad = [{"image_id": 999, "category_id": 1, "bbox": [0, 0, 4, 4], "score": 0.9}]
        # image 999 is not in the ground truth, so pycocotools rejects the results
        cb._run_eval = lambda: cb._score_results(bad, [1])
        logs: Dict[str, Any] = {}
        cb.on_epoch_end(0, logs)
        assert math.isnan(logs["val_map50"])

    def test_detections_on_images_without_ground_truth_are_nan_not_zero(self, tmp_path):
        cb = self._setup(tmp_path)
        cb.coco.dataset["images"].append(
            {"id": 2, "height": 32, "width": 32, "file_name": "y.jpg"}
        )
        cb.coco.createIndex()
        det = [{"image_id": 2, "category_id": 1, "bbox": [0, 0, 4, 4], "score": 0.9}]
        ap50, ap5095 = cb._score_results(det, [2])
        assert math.isnan(ap50) and math.isnan(ap5095)

    def test_no_detections_and_no_ground_truth_is_nan(self, tmp_path):
        cb = self._setup(tmp_path)
        cb.coco.dataset["images"].append(
            {"id": 2, "height": 32, "width": 32, "file_name": "y.jpg"}
        )
        cb.coco.createIndex()
        ap50, ap5095 = cb._score_results([], [2])
        assert math.isnan(ap50) and math.isnan(ap5095)

    def test_no_detections_with_ground_truth_stays_a_true_zero(self, tmp_path):
        """The both-ways twin: the model really found nothing, so 0.0 is correct."""
        cb = self._setup(tmp_path)
        ap50, ap5095 = cb._score_results([], [1])
        assert ap50 == 0.0 and ap5095 == 0.0


class TestImageIdsAreReadLive:
    def test_a_loader_that_reorders_after_construction_is_scored_in_its_live_order(
        self, tmp_path
    ):
        """``PyDataset.on_epoch_end`` reshuffles the real loader after the
        callback copied ``image_ids``; scoring against the stale copy turned a
        perfect 1.0 into 0.0 (measured in the plan's findings)."""
        import json
        from pycocotools.coco import COCO
        from dl_techniques.callbacks.coco_map_callback import COCOMAPCallback

        gt = {
            "images": [
                {"id": 1, "height": 32, "width": 32, "file_name": "a.jpg"},
                {"id": 2, "height": 32, "width": 32, "file_name": "b.jpg"},
            ],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1,
                 "bbox": [4, 4, 8, 8], "area": 64, "iscrowd": 0},
            ],
            "categories": [{"id": 1, "name": "a"}],
        }
        path = os.path.join(str(tmp_path), "gt.json")
        with open(path, "w") as f:
            json.dump(gt, f)
        fake = MagicMock()
        fake.coco = COCO(path)
        fake.image_ids = [1, 2]
        fake.idx_to_cat_id = {0: 1}
        fake.config = MagicMock()
        fake.__len__ = lambda self=None: 1
        fake.__getitem__ = lambda self=None, i=0: (
            np.zeros((2, 32, 32, 3), dtype=np.float32), {},
        )
        cb = COCOMAPCallback(
            val_loader=fake, image_size=32, num_classes=1, reg_max=4,
            strides=(4, 8, 16), score_threshold=0.99,
        )
        anchors = sum((32 // s) ** 2 for s in (4, 8, 16))
        model = MagicMock()
        model.return_value = {
            "detection": keras.ops.convert_to_tensor(
                np.zeros((2, anchors, 4 * 4 + 1), dtype=np.float32)
            )
        }
        cb.set_model(model)

        seen: List[List[int]] = []
        cb._score_results = lambda results, ids: (seen.append(list(ids)) or (0.0, 0.0))

        cb.on_epoch_end(0, {})
        assert seen[-1] == [1, 2]
        fake.image_ids = [2, 1]  # the loader reshuffled after construction
        cb.on_epoch_end(1, {})
        assert seen[-1] == [2, 1]


# ---------------------------------------------------------------------------
# Construction validation
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_missing_attrs_raises(self):
        from dl_techniques.callbacks.coco_map_callback import COCOMAPCallback
        loader = MagicMock(spec=[])  # no attrs
        with pytest.raises(AttributeError, match="coco"):
            COCOMAPCallback(
                val_loader=loader, image_size=32, num_classes=1,
                reg_max=4, strides=(4, 8, 16),
            )


# ---------------------------------------------------------------------------
# The lifted scoring: build_results and score_detections (plan d5e5ea4c step 3, D-031, D-040)
# ---------------------------------------------------------------------------
#
# The callback and the detection task share ONE result builder and ONE scorer. The oracle below is the pre-change
# callback's own code, kept BY VALUE (not imported) so that a later edit of the module cannot move the reference.

CAT_IDS = [3, 7, 11, 18, 25]
SIZE = 96


def _coco_from(images, annotations):
    from pycocotools.coco import COCO

    coco = COCO()
    coco.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": c, "name": str(c)} for c in CAT_IDS],
    }
    coco.createIndex()
    return coco


def _world(n_images=100, seed=0):
    """100 images of mixed shapes: 1 to 6 boxes of 5 classes, about one in twenty a crowd region, every twentieth empty.

    :return: ``(coco, sizes_hw, per_image)``; ``per_image[i]`` is the ``(boxes at SIZE, scores, class indices)`` of a
        noisy detector over image ``i + 1`` (jittered ground truth with some wrong classes, plus false positives).
        Every box starts at or after the left and top edge, where the pre-change clip and the new one agree.
    """
    rng = np.random.default_rng(seed)
    images, annotations, sizes_hw, per_image = [], [], {}, []
    for image_id in range(1, n_images + 1):
        h, w = int(rng.integers(60, 121)), int(rng.integers(80, 161))
        images.append({"id": image_id, "height": h, "width": w, "file_name": f"{image_id}.jpg"})
        sizes_hw[image_id] = (h, w)
        boxes, scores, classes = [], [], []
        for _ in range(0 if image_id % 20 == 0 else int(rng.integers(1, 7))):
            bw, bh = rng.uniform(0.15, 0.5) * w, rng.uniform(0.15, 0.5) * h
            x, y = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
            crowd = int(rng.random() < 0.05)
            cat = int(rng.choice(CAT_IDS))
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": cat,
                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": crowd,
            })
            if crowd or rng.random() > 0.75:
                continue
            jitter = rng.normal(0, 0.08, 4) * np.array([bw, bh, bw, bh])
            x1, y1 = max(x + jitter[0], 0.0), max(y + jitter[1], 0.0)
            x2, y2 = x + bw + jitter[2], y + bh + jitter[3]
            boxes.append([x1 * SIZE / w, y1 * SIZE / h, x2 * SIZE / w, y2 * SIZE / h])
            scores.append(rng.uniform(0.2, 1.0))
            classes.append(CAT_IDS.index(cat) if rng.random() < 0.85 else int(rng.integers(0, 5)))
        for _ in range(3):
            x1, y1 = rng.uniform(0, 0.7 * SIZE, 2)
            boxes.append([x1, y1, x1 + rng.uniform(5, 30), y1 + rng.uniform(5, 30)])
            scores.append(rng.uniform(0.01, 0.4))
            classes.append(int(rng.integers(0, 5)))
        per_image.append((np.array(boxes, dtype=np.float32), np.array(scores, dtype=np.float32),
                          np.array(classes, dtype=np.int32)))
    return _coco_from(images, annotations), sizes_hw, per_image


def _legacy_oracle(coco, per_image, image_ids, sizes_hw, idx_to_cat_id, image_size):
    """The pre-change ``_run_eval`` result loop and ``_score_results``, copied by value: ``(ap50, ap5095)``."""
    from pycocotools.cocoeval import COCOeval

    results = []
    for (kept_b, kept_s, kept_c), image_id in zip(per_image, image_ids):
        if kept_b.shape[0] == 0:
            continue
        orig_h, orig_w = sizes_hw[image_id]
        sx, sy = orig_w / image_size, orig_h / image_size
        x1, y1, x2, y2 = kept_b[:, 0] * sx, kept_b[:, 1] * sy, kept_b[:, 2] * sx, kept_b[:, 3] * sy
        w, h = np.clip(x2 - x1, 0, None), np.clip(y2 - y1, 0, None)
        x1, y1 = np.clip(x1, 0, orig_w), np.clip(y1, 0, orig_h)
        w, h = np.clip(w, 0, orig_w - x1), np.clip(h, 0, orig_h - y1)
        for j in range(kept_b.shape[0]):
            cat_id = idx_to_cat_id.get(int(kept_c[j]))
            if cat_id is None or w[j] <= 0 or h[j] <= 0:
                continue
            results.append({"image_id": int(image_id), "category_id": int(cat_id),
                            "bbox": [float(x1[j]), float(y1[j]), float(w[j]), float(h[j])], "score": float(kept_s[j])})
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco.loadRes(results)
        coco_eval = COCOeval(coco, coco_dt, "bbox")
        coco_eval.params.imgIds = sorted(set(image_ids))
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    return float(coco_eval.stats[1]), float(coco_eval.stats[0]), results


IDX_TO_CAT = {i: c for i, c in enumerate(CAT_IDS)}


class TestTheLiftedScoringEqualsThePreChangeCallback:
    def test_the_results_and_both_scores_equal_the_pre_change_code_on_100_images(self):
        from dl_techniques.callbacks.coco_map_callback import build_results, score_detections

        coco, sizes_hw, per_image = _world()
        ids = list(range(1, 101))
        old50, old5095, old_results = _legacy_oracle(coco, per_image, ids, sizes_hw, IDX_TO_CAT, SIZE)
        results = build_results(per_image, ids, sizes_hw, IDX_TO_CAT, SIZE)
        assert [(r["image_id"], r["category_id"]) for r in results] == [
            (r["image_id"], r["category_id"]) for r in old_results
        ]
        ap50, ap5095, _ = score_detections(coco, results, ids, CAT_IDS)
        assert 0.1 < ap50 < 0.95, "the fixture detector is neither empty nor perfect"
        assert abs(ap50 - old50) < 1e-9 and abs(ap5095 - old5095) < 1e-9

    def test_the_callbacks_score_results_is_the_lifted_function_over_every_category_of_its_coco(
        self, monkeypatch, tmp_path
    ):
        import dl_techniques.callbacks.coco_map_callback as module

        seen = []
        monkeypatch.setattr(module, "score_detections", lambda *args: seen.append(args) or (0.5, 0.25, {}))
        cb = TestScoreResults()._build_callback(TestScoreResults()._make_fake_loader(tmp_path))
        results = [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}]
        assert cb._score_results(results, [1, 2]) == (0.5, 0.25)
        (args,) = seen
        assert args[0] is cb.coco and args[1] is results and list(args[2]) == [1, 2]
        assert sorted(args[3]) == sorted(cb.coco.getCatIds())

    def test_an_image_set_with_only_crowd_regions_is_nan_in_the_callback_as_it_is_refused_by_the_function(self, tmp_path):
        """D-031: ground truth means a non-crowd annotation; the callback keeps its NaN for a set with none."""
        cb = TestScoreResults()._build_callback(TestScoreResults()._make_fake_loader(tmp_path))
        for annotation in cb.coco.dataset["annotations"]:
            annotation["iscrowd"] = 1
        cb.coco.createIndex()
        for results in ([], [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "score": 0.9}]):
            ap50, ap5095 = cb._score_results(results, [1, 2])
            assert math.isnan(ap50) and math.isnan(ap5095)


class TestScoreDetections:
    def test_the_mean_of_the_per_class_ap50_is_the_ap50_and_a_class_without_ground_truth_is_nan(self):
        from dl_techniques.callbacks.coco_map_callback import build_results, score_detections

        coco, sizes_hw, per_image = _world()
        ids = [1]
        results = build_results(per_image[:1], ids, sizes_hw, IDX_TO_CAT, SIZE)
        ap50, _, per_class = score_detections(coco, results, ids, CAT_IDS)
        assert sorted(per_class) == sorted(CAT_IDS)
        with_gt = {a["category_id"] for a in coco.loadAnns(coco.getAnnIds(imgIds=ids, iscrowd=False))}
        assert with_gt and with_gt != set(CAT_IDS), "the fixture has a class that is absent from these images"
        for cat, value in per_class.items():
            assert math.isnan(value) == (cat not in with_gt)
        finite = [v for v in per_class.values() if not math.isnan(v)]
        assert abs(sum(finite) / len(finite) - ap50) < 1e-12

    def test_the_per_class_ap50_is_read_at_iou_one_half_and_not_at_a_stricter_threshold(self):
        """One box per class at a known IoU with its ground truth: 0.52 and 0.75 pass IoU 0.50 and fail 0.60 (the next threshold of the grid) and above."""
        from dl_techniques.callbacks.coco_map_callback import score_detections

        def box(image_id, category):
            return {"id": image_id, "image_id": image_id, "category_id": category, "bbox": [0.0, 0.0, 100.0, 100.0], "area": 10000.0, "iscrowd": 0}

        images = [{"id": i, "height": 200, "width": 200, "file_name": f"{i}.jpg"} for i in (1, 2, 3, 4)]
        coco = _coco_from(images, [box(1, 3), box(2, 7), box(3, 11), box(4, 18)])
        #: height of the detection against a ground-truth box of 100 x 100 at the same corner: IoU is height / 100 (exact in floats)
        heights = {1: 52.0, 2: 75.0, 3: 100.0, 4: 40.0}
        detections = [{"image_id": i, "category_id": cat, "bbox": [0.0, 0.0, 100.0, heights[i]], "score": 0.9}
                      for i, cat in zip((1, 2, 3, 4), (3, 7, 11, 18))]
        ap50, _, per_class = score_detections(coco, detections, [1, 2, 3, 4], CAT_IDS)
        for cat in (3, 7, 11):
            assert per_class[cat] == pytest.approx(1.0, abs=1e-9), per_class
        assert per_class[18] == 0.0, "IoU 0.40 is below the 0.50 threshold: a miss"
        assert math.isnan(per_class[25]), "no ground truth for this class"
        assert abs(ap50 - 0.75) < 1e-9 and abs(np.nanmean(list(per_class.values())) - ap50) < 1e-9

    def test_the_category_restriction_is_honoured_and_equals_an_independent_cocoeval(self):
        import contextlib
        import io

        from pycocotools.cocoeval import COCOeval

        from dl_techniques.callbacks.coco_map_callback import build_results, score_detections

        coco, sizes_hw, per_image = _world()
        ids = list(range(1, 101))
        results = build_results(per_image, ids, sizes_hw, IDX_TO_CAT, SIZE)
        ap50, _, per_class = score_detections(coco, results, ids, [7])
        assert list(per_class) == [7]
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(coco, coco.loadRes(results), "bbox")
            ev.params.imgIds, ev.params.catIds = ids, [7]
            ev.evaluate(), ev.accumulate(), ev.summarize()
        assert abs(ap50 - float(ev.stats[1])) < 1e-12 and abs(per_class[7] - ap50) < 1e-12
        full, _, per_full = score_detections(coco, results, ids, CAT_IDS)
        assert abs(full - ap50) > 1e-3, "the restricted score differs from the all-class one"

    def test_ground_truth_fed_back_as_detections_scores_one_and_a_deranged_class_scores_nothing(self):
        from dl_techniques.callbacks.coco_map_callback import score_detections

        coco, _, _ = _world()
        ids = list(range(1, 101))
        truth = [a for a in coco.dataset["annotations"] if not a["iscrowd"]]
        perfect = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": list(a["bbox"]), "score": 0.9}
                   for a in truth]
        ap50, ap5095, per_class = score_detections(coco, perfect, ids, CAT_IDS)
        assert ap50 == 1.0 and ap5095 == 1.0 and set(per_class.values()) == {1.0}
        shifted = [dict(d, category_id=CAT_IDS[(CAT_IDS.index(d["category_id"]) + 1) % 5]) for d in perfect]
        assert score_detections(coco, shifted, ids, CAT_IDS)[0] <= 0.05

    def test_no_detections_with_ground_truth_is_a_true_zero_per_class_included(self):
        from dl_techniques.callbacks.coco_map_callback import score_detections

        coco, _, _ = _world()
        ids = [1]
        ap50, ap5095, per_class = score_detections(coco, [], ids, CAT_IDS)
        assert ap50 == 0.0 and ap5095 == 0.0
        with_gt = {a["category_id"] for a in coco.loadAnns(coco.getAnnIds(imgIds=ids, iscrowd=False))}
        assert {c for c, v in per_class.items() if v == 0.0} == with_gt
        assert set(CAT_IDS) - with_gt, "the fixture image lacks a class"
        assert {c for c, v in per_class.items() if math.isnan(v)} == set(CAT_IDS) - with_gt

    def test_images_without_a_non_crowd_annotation_are_refused_with_or_without_detections(self):
        from dl_techniques.callbacks.coco_map_callback import NoGroundTruth, score_detections

        coco = _coco_from(
            [{"id": i, "height": 40, "width": 40, "file_name": f"{i}.jpg"} for i in (1, 2)],
            [{"id": 1, "image_id": 2, "category_id": 3, "bbox": [5, 5, 10, 10], "area": 100, "iscrowd": 1}],
        )
        assert issubclass(NoGroundTruth, ValueError)
        det = [{"image_id": 1, "category_id": 3, "bbox": [5, 5, 10, 10], "score": 0.9}]
        for ids in ([1], [2], [1, 2]):
            for detections in ([], det):
                with pytest.raises(NoGroundTruth):
                    score_detections(coco, detections, ids, CAT_IDS)

    def test_a_failure_of_the_scorer_propagates_and_is_never_a_score(self):
        from dl_techniques.callbacks.coco_map_callback import score_detections

        coco, _, _ = _world()
        stray = [{"image_id": 9999, "category_id": 3, "bbox": [0, 0, 5, 5], "score": 0.9}]
        with pytest.raises(AssertionError):
            score_detections(coco, stray, [1, 2, 3], CAT_IDS)


class TestBuildResults:
    def test_the_stretch_is_inverted_per_axis_and_the_box_is_xywh_in_original_pixels(self):
        from dl_techniques.callbacks.coco_map_callback import build_results

        boxes = np.array([[10.0, 20.0, 30.0, 60.0]], dtype=np.float32)
        (r,) = build_results([(boxes, np.array([0.5], np.float32), np.array([1], np.int32))], [7], {7: (50, 200)},
                             {0: 3, 1: 7}, 100)
        assert r["image_id"] == 7 and r["category_id"] == 7 and r["score"] == 0.5
        assert r["bbox"] == pytest.approx([20.0, 10.0, 40.0, 20.0])  # width x2, height x0.5

    @pytest.mark.parametrize(
        "box, expected",
        [
            ([-5.0, 10.0, 30.0, 40.0], [0.0, 10.0, 30.0, 30.0]),  # left overhang: the box is cut, not shifted
            ([10.0, -8.0, 40.0, 30.0], [10.0, 0.0, 30.0, 30.0]),  # top overhang
            ([80.0, 70.0, 130.0, 150.0], [80.0, 70.0, 20.0, 30.0]),  # right and bottom overhang
        ],
    )
    def test_a_box_is_clipped_to_the_image_by_cutting_it(self, box, expected):
        from dl_techniques.callbacks.coco_map_callback import build_results

        (r,) = build_results([(np.array([box], np.float32), np.array([0.9], np.float32), np.array([0], np.int32))],
                             [1], {1: (100, 100)}, {0: 3}, 100)
        assert r["bbox"] == pytest.approx(expected)

    def test_unknown_classes_and_boxes_with_no_area_left_are_dropped_and_an_empty_image_gives_nothing(self):
        from dl_techniques.callbacks.coco_map_callback import build_results

        boxes = np.array([[10, 10, 30, 30], [10, 10, 30, 30], [120, 10, 150, 30], [20, 20, 20, 40]], dtype=np.float32)
        per_image = [
            (boxes, np.full(4, 0.5, np.float32), np.array([0, 9, 0, 0], np.int32)),
            (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)),
        ]
        results = build_results(per_image, [1, 2], {1: (100, 100), 2: (100, 100)}, {0: 3}, 100)
        assert [(r["image_id"], r["category_id"], r["bbox"]) for r in results] == [(1, 3, [10.0, 10.0, 20.0, 20.0])]
